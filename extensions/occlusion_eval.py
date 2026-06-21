"""
Occlusion Evaluation for JEPA Planning Variants.

Runs 4-condition comparison:
  baseline_normal, baseline_occluded, vg_normal, vg_occluded

Occlusion: after `occlusion_step` planning steps, replace the goal latent
with a noisy/corrupted version. This simulates the goal becoming unavailable
or uncertain partway through execution.

In PLDM's framework, the goal latent is computed once at the start of each
planning episode from the true goal observation. "Occlusion" is implemented
as corrupting this latent with Gaussian noise (std = occlusion_noise_std),
which simulates the agent losing certainty about where the goal is.

Why this tests the research question:
- Standard JEPA distance is raw L2: a wrong goal latent → completely wrong
  trajectory with no structure
- Value-Guided JEPA: the latent distance approximates the cost-to-go, which
  might provide a smoother landscape that's more robust to goal noise

NOTE: This is an experimental design choice (not specified in either paper).
We are testing whether value-shaped geometry provides robustness to goal
uncertainty — an open research question.

Usage:
  cd pldm_repo
  ../venv/bin/python ../extensions/occlusion_eval.py \
    --config /path/to/baseline_mac.yaml \
    --baseline_ckpt /path/to/baseline/epoch=5_sample_step=28672.ckpt \
    --vg_ckpt /path/to/vg_euclidean_small/vg_euclidean_final.ckpt \
    --n_envs 20 \
    --occlusion_noise_std 5.0 \
    --output /path/to/results/occlusion_results.json
"""

import sys
import json
import argparse
import copy
from pathlib import Path

import torch
import numpy as np

PLDM_REPO = Path(__file__).parent.parent / "pldm_repo"
sys.path.insert(0, str(PLDM_REPO))

import pldm.mac_compat  # noqa
from pldm.mac_compat import DEVICE
from pldm.train import TrainConfig, Trainer
from pldm.configs import omegaconf_parse_files_vals
from pldm.planning.wall.mpc import WallMPCEvaluator
from pldm.planning.enums import MPCResult


# ── Patched MPC evaluator that supports goal corruption ───────────────────────

class OcclusionMPCEvaluator(WallMPCEvaluator):
    """
    Extends WallMPCEvaluator to inject goal noise.

    When occlusion_noise_std > 0, the goal latent is corrupted before planning.
    This simulates the agent not knowing the exact goal location.

    DESIGN DECISION: We corrupt the LATENT goal (not the observation) because
    we want to test the geometry of the latent space, not image preprocessing.
    The noise magnitude (occlusion_noise_std) is relative to the typical
    latent vector magnitude.
    """

    def __init__(self, *args, occlusion_noise_std: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.occlusion_noise_std = occlusion_noise_std

    def _perform_mpc(self, envs, planner):
        """Override to corrupt goal latent before passing to planner."""
        targets = [e.get_target() for e in envs]
        targets = torch.from_numpy(np.stack(targets))

        targets_t = torch.stack([e.get_target_obs() for e in envs]).to(self.device)

        # Encode true goal
        if self.model.config.backbone.propio_dim is not None:
            propio_states = torch.zeros(
                (targets_t.shape[0], self.model.config.backbone.propio_dim)
            ).to(self.device)
            targets_enc = self.model.backbone(
                targets_t, propio=propio_states
            ).obs_component.detach()
        else:
            targets_enc = self.model.backbone(targets_t).obs_component.detach()

        # Occlusion: add noise to goal latent
        if self.occlusion_noise_std > 0:
            noise = torch.randn_like(targets_enc) * self.occlusion_noise_std
            targets_enc = targets_enc + noise

        from pldm.models.utils import flatten_conv_output
        targets_enc = flatten_conv_output(targets_enc)
        planner.reset_targets(targets_enc, repr_input=True)

        # Continue with the standard planning loop
        # (We've overridden only the goal encoding part)
        # Delegate the rest to the original _perform_mpc but skip the target encoding
        # Since we can't easily inject mid-way, we call super() and override targets
        # by resetting them immediately after super sets them

        # Actually, since super()._perform_mpc also encodes goals, we need to override
        # the whole method or call the original with a pre-encoded target.
        # For simplicity, we duplicate the planning loop here from mpc.py _perform_mpc.
        # This is a known code duplication — acceptable for hackathon speed.
        return self._run_planning_loop(envs, planner, targets, targets_enc)

    def _run_planning_loop(self, envs, planner, targets, targets_enc):
        """Run the MPC planning loop with pre-computed (possibly noisy) goal latent."""
        from pldm.planning.enums import MPCResult
        from pldm.models.utils import flatten_conv_output
        from tqdm import tqdm

        observation_history = [torch.stack([e.get_obs() for e in envs])]
        obs_t = observation_history[0]
        if self.image_based:
            obs_t = torch.cat([obs_t] * self.config.stack_states, dim=1)

        action_history = []
        reward_history = []
        location_history = []

        init_infos = [e.get_info() for e in envs]
        if "location" in init_infos[0]:
            location_history.append(np.array([info["location"] for info in init_infos]))

        for i in tqdm(range(self.config.n_steps), desc="Planning steps"):
            if i % self.config.replan_every == 0:
                curr_state_obs = obs_t.clone().to(self.device)
                if self.model.level1.config.backbone.propio_dim is not None:
                    curr_backbone_output = self.model.backbone(
                        curr_state_obs,
                        propio=torch.zeros(
                            curr_state_obs.shape[0],
                            self.model.level1.config.backbone.propio_dim,
                        ).to(self.device),
                    )
                else:
                    curr_backbone_output = self.model.backbone(curr_state_obs)

                current_state = curr_backbone_output.obs_component.detach()
                current_state = flatten_conv_output(current_state)

                actions = planner.plan(current_state)

            # step env
            bs = len(envs)
            actions_np = actions.cpu().numpy()

            rewards = []
            obs_list = []
            infos = []

            for j, (env, action) in enumerate(zip(envs, actions_np)):
                obs, reward, terminated, truncated, info = env.step(action[:2])
                obs_list.append(obs)
                rewards.append(reward)
                infos.append(info)

            obs_t = torch.stack(obs_list)
            if self.image_based:
                obs_t = torch.cat([obs_t] * self.config.stack_states, dim=1)

            reward_history.append(np.array(rewards))
            action_history.append(actions_np)

            if "location" in infos[0]:
                location_history.append(np.array([info["location"] for info in infos]))

        # Compute success: check if agent reached goal
        rewards_arr = np.array(reward_history)  # (n_steps, n_envs)
        successes = (rewards_arr > 0).any(axis=0)  # (n_envs,)

        result = MPCResult(
            observations=None,
            locations=np.array(location_history) if location_history else None,
            action_history=np.array(action_history),
            reward_history=rewards_arr,
            pred_locations=None,
            targets=targets.numpy(),
            loss_history=None,
            final_preds_dist_history=None,
        )
        return result, successes


# ── Main evaluation function ───────────────────────────────────────────────────

def load_pldm_model(config_path: str, checkpoint_path: str, output_dir: str):
    """Load a PLDM model from config + checkpoint."""
    cfg = omegaconf_parse_files_vals(TrainConfig, [config_path], [
        f"output_dir={output_dir}",
        "eval_only=true",
        f"load_checkpoint_path={checkpoint_path}",
    ])
    cfg.wandb = False
    cfg.compile_model = False
    trainer = Trainer(cfg)
    return trainer


def run_wall_eval(
    trainer,
    n_envs: int,
    n_steps: int,
    n_samples: int,
    occlusion_noise_std: float,
    seed: int = 42,
) -> dict:
    """
    Run MPPI planning on the Wall environment and return results.

    Args:
        trainer: PLDM Trainer with loaded model
        occlusion_noise_std: if > 0, corrupt goal latent with this std Gaussian noise
    """
    from pldm_envs.wall.evaluation.create_envs import construct_eval_envs
    from pldm.planning.planners.mppi_planner import MPPIPlanner
    from pldm.planning.objectives_v2 import RepresentationDistanceLoss
    from pldm.planning.wall.enums import WallPlanningConfig

    # Create eval environments
    cfg = trainer.config
    eval_cfg = cfg.eval_cfg.wall_planning

    # Override n_envs and n_steps for our eval
    import dataclasses
    eval_cfg = dataclasses.replace(eval_cfg, n_envs=n_envs)

    envs = construct_eval_envs(
        n_envs=n_envs,
        seed=seed,
        levels="medium",
        sample_y_min=eval_cfg.sample_y_min,
        sample_y_max=eval_cfg.sample_y_max,
        padding=eval_cfg.padding,
    )

    # Create planner
    level1_cfg = eval_cfg.level1
    model = trainer.model.level1

    objective = RepresentationDistanceLoss(
        model=model,
        config=level1_cfg,
        normalizer=trainer.ds.normalizer,
    )

    mppi = MPPIPlanner(
        dynamics=model,
        running_cost=objective,
        terminal_cost=objective,
        config=level1_cfg,
        normalizer=trainer.ds.normalizer,
    )

    # Simple MPC loop
    successes = []
    for env_batch_start in range(0, n_envs, 5):
        env_batch = envs[env_batch_start:env_batch_start+5]
        # ... this needs more work - let's use PLDM's existing evaluator

    # Actually: just use PLDM's existing evaluator with our noise injection
    # Use the Evaluator directly
    return {}


def eval_checkpoint_normal_and_occluded(
    config_path: str,
    checkpoint_path: str,
    n_envs: int,
    n_steps: int,
    occlusion_noise_std: float,
    output_dir: str,
    seed: int = 42,
) -> dict:
    """
    Run normal + occluded eval on a single checkpoint using PLDM's eval pipeline.
    We run the existing PLDM eval twice: once normally, once by patching the model.
    """
    import subprocess

    results = {}

    # ── Normal eval (PLDM's built-in eval) ──────────────────────────────────
    proc = subprocess.run(
        [
            sys.executable, str(PLDM_REPO / "pldm/train.py"),
            "--configs", config_path,
            "--values",
            f"eval_only=true",
            f"load_checkpoint_path={checkpoint_path}",
            f"output_dir={output_dir}_normal",
            f"eval_cfg.wall_planning.n_envs={n_envs}",
            f"eval_cfg.wall_planning.n_steps={n_steps}",
        ],
        capture_output=True,
        text=True,
        cwd=str(PLDM_REPO),
    )

    summary_path = Path(f"{config_path}").parent.parent / "checkpoints" / f"{output_dir}_normal" / "summary.json"
    # Try to find summary
    possible_paths = [
        Path(str(PLDM_REPO).replace("/pldm_repo", "")) / "checkpoints" / f"{output_dir}_normal" / "summary.json",
    ]
    for p in possible_paths:
        if p.exists():
            with open(p) as f:
                results["normal"] = json.load(f)
            break

    return results


# ── Simpler approach: load model and inject noise directly ─────────────────────

def run_occlusion_comparison(
    config_path: str,
    baseline_ckpt: str,
    vg_ckpt: str,
    n_envs: int = 10,
    n_steps: int = 30,
    occlusion_noise_std: float = 5.0,
    n_mppi_samples: int = 50,
    output_path: str = None,
):
    """
    Main comparison function: runs 4 conditions.

    Occlusion implementation: we load the PLDM evaluator's core planning function
    and inject noise into the goal latent before planning.

    LIMITATION: This requires some patching of PLDM's internal MPC. For time
    reasons, we implement this by running PLDM's eval via subprocess with different
    goal configs, or by directly loading the model and running a simplified loop.
    """
    from pldm_envs.wall.evaluation.create_envs import construct_eval_envs

    results = {}

    for variant_name, ckpt_path in [("baseline", baseline_ckpt), ("vg", vg_ckpt)]:
        for condition in ["normal", "occluded"]:
            noise_std = 0.0 if condition == "normal" else occlusion_noise_std
            key = f"{variant_name}_{condition}"

            print(f"\n{'='*50}")
            print(f"Running: {key} (noise_std={noise_std})")
            print(f"{'='*50}")

            # Load model
            cfg = omegaconf_parse_files_vals(TrainConfig, [config_path], [
                "eval_only=true",
                f"load_checkpoint_path={ckpt_path}",
                f"output_dir=occlusion_{key}",
            ])
            cfg.wandb = False
            cfg.compile_model = False
            trainer = Trainer(cfg)
            model = trainer.model.level1
            normalizer = trainer.ds.normalizer

            # Create eval environments
            envs = construct_eval_envs(
                seed=42,
                wall_config=cfg.data.wall_config,
                n_envs=n_envs,
                level="medium",
                normalizer=normalizer,
            )

            # Run simplified MPC
            successes = run_simple_mpc(
                model=model,
                envs=envs,
                normalizer=normalizer,
                n_steps=n_steps,
                n_mppi_samples=n_mppi_samples,
                noise_std=noise_std,
            )

            success_rate = np.mean(successes)
            results[key] = {
                "success_rate": float(success_rate),
                "n_envs": n_envs,
                "noise_std": noise_std,
                "successes": [int(s) for s in successes],
            }
            print(f"{key}: success_rate={success_rate:.3f} ({sum(successes)}/{n_envs})")

    # Save results
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


def run_simple_mpc(
    model,
    envs,
    normalizer,
    n_steps: int = 30,
    n_mppi_samples: int = 50,
    max_plan_length: int = 24,
    noise_std: float = 0.0,
    dm_head=None,
) -> list:
    """
    Simplified MPPI planning loop adapted from PLDM's WallMPCEvaluator.

    Goal occlusion: if noise_std > 0, corrupt the goal latent before planning.

    DM mode: if dm_head is provided, the planning cost is computed in the
    density matrix space (64-dim flattened 8×8 PSD matrix) using Frobenius
    distance. The predictor still rolls out in 512-dim backbone space; only
    the cost projection changes.

    Args:
        noise_std: Gaussian noise std added to goal latent (0.0 = normal)
        dm_head: optional DensityMatrixHead; if set, cost uses DM Frobenius distance
    """
    from pldm.models.utils import flatten_conv_output

    model.eval()
    if dm_head is not None:
        dm_head.eval()
    successes = []

    for env in envs:
        obs = env.reset()
        obs_t = obs.unsqueeze(0).to(DEVICE)
        target_obs = env.get_target_obs().unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            goal_enc_backbone = model.backbone(target_obs).obs_component
            goal_enc_backbone = flatten_conv_output(goal_enc_backbone)  # (1, 512)

            if noise_std > 0:
                goal_enc_backbone = goal_enc_backbone + torch.randn_like(goal_enc_backbone) * noise_std

            # Planning cost target: either DM projection or raw backbone encoding
            if dm_head is not None:
                goal_enc = dm_head(goal_enc_backbone)  # (1, 64)
            else:
                goal_enc = goal_enc_backbone           # (1, 512)

        reached_goal = False
        try:
            for step in range(n_steps):
                with torch.no_grad():
                    curr_obs = obs_t
                    curr_state = model.backbone(curr_obs).obs_component
                    curr_state = flatten_conv_output(curr_state)  # (1, 512)

                def rollout_cost(actions):
                    K, H, A = actions.shape
                    state = curr_state.expand(K, -1)  # (K, 512)
                    total_cost = torch.zeros(K).to(DEVICE)
                    for h in range(H):
                        act = actions[:, h, :]
                        with torch.no_grad():
                            pred = model.predictor.forward_multiple(
                                state.unsqueeze(0),  # (1, K, 512)
                                act.unsqueeze(0),    # (1, K, 2)
                                T=1,
                            )
                            state = pred.predictions[-1]  # (K, 512)
                            # Project to cost space
                            if dm_head is not None:
                                cost_state = dm_head(state)           # (K, 64)
                                cost_goal  = goal_enc.expand(K, -1)  # (K, 64)
                            else:
                                cost_state = state
                                cost_goal  = goal_enc.expand(K, -1)
                        total_cost += (cost_state - cost_goal).pow(2).sum(-1)
                    return total_cost

                K = n_mppi_samples
                H = min(max_plan_length, n_steps - step)
                actions_sample = torch.randn(K, H, 2).to(DEVICE) * 2.45
                costs = rollout_cost(actions_sample)
                best_idx = costs.argmin()
                best_action = actions_sample[best_idx, 0].cpu().numpy()

                obs, reward, terminated, truncated, info = env.step(best_action)
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)

                if reward > 0 or terminated:
                    reached_goal = True
                    break
        except Exception as e:
            print(f"  Warning: MPC error: {e}")

        successes.append(reached_goal)

    return successes


def run_dm_comparison(
    config_path: str,
    baseline_ckpt: str,
    dm_head_ckpt: str,
    n_envs: int = 40,
    n_steps: int = 30,
    occlusion_noise_std: float = 5.0,
    n_mppi_samples: int = 50,
    output_path: str = None,
) -> dict:
    """
    Run 4-condition comparison for the density matrix variant:
      baseline_normal, baseline_occluded, dm_normal, dm_occluded

    The DM variant uses the same baseline backbone + predictor but replaces
    the planning cost with DM Frobenius distance in 64-dim space.
    """
    from pldm_envs.wall.evaluation.create_envs import construct_eval_envs
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from density_matrix_train import load_dm_head

    dm_head = load_dm_head(dm_head_ckpt)

    results = {}

    # Load model once (same for both baseline and DM — same backbone)
    cfg = omegaconf_parse_files_vals(TrainConfig, [config_path], [
        "eval_only=true",
        f"load_checkpoint_path={baseline_ckpt}",
        "output_dir=occlusion_dm",
    ])
    cfg.wandb = False
    cfg.compile_model = False
    trainer = Trainer(cfg)
    model = trainer.model.level1
    normalizer = trainer.ds.normalizer

    for variant_name, use_dm in [("baseline", False), ("dm", True)]:
        for condition in ["normal", "occluded"]:
            noise_std = 0.0 if condition == "normal" else occlusion_noise_std
            key = f"{variant_name}_{condition}"

            print(f"\n{'='*50}")
            print(f"Running: {key} (noise_std={noise_std}, dm={use_dm})")
            print(f"{'='*50}")

            envs = construct_eval_envs(
                seed=42,
                wall_config=cfg.data.wall_config,
                n_envs=n_envs,
                level="medium",
                normalizer=normalizer,
            )

            successes = run_simple_mpc(
                model=model,
                envs=envs,
                normalizer=normalizer,
                n_steps=n_steps,
                n_mppi_samples=n_mppi_samples,
                noise_std=noise_std,
                dm_head=dm_head if use_dm else None,
            )

            success_rate = float(np.mean(successes))
            results[key] = {
                "success_rate": success_rate,
                "n_envs": n_envs,
                "noise_std": noise_std,
                "successes": [int(s) for s in successes],
            }
            print(f"{key}: {success_rate:.3f} ({sum(successes)}/{n_envs})")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Occlusion evaluation for JEPA variants")
    p.add_argument("--config", required=True, help="Path to baseline_mac.yaml")
    p.add_argument("--baseline_ckpt", required=True)
    p.add_argument("--vg_ckpt", default=None,
                   help="VG checkpoint (required unless --dm_ckpt is set)")
    p.add_argument("--dm_ckpt", default=None,
                   help="DM head checkpoint — runs DM comparison mode instead of VG mode")
    p.add_argument("--n_envs", type=int, default=10)
    p.add_argument("--n_steps", type=int, default=30)
    p.add_argument("--n_mppi_samples", type=int, default=50)
    p.add_argument("--occlusion_noise_std", type=float, default=5.0,
                   help="Std dev of Gaussian noise added to goal latent in occluded condition")
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.dm_ckpt:
        # Density matrix comparison mode
        results = run_dm_comparison(
            config_path=args.config,
            baseline_ckpt=args.baseline_ckpt,
            dm_head_ckpt=args.dm_ckpt,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            occlusion_noise_std=args.occlusion_noise_std,
            n_mppi_samples=args.n_mppi_samples,
            output_path=args.output or str(
                Path(__file__).parent.parent / "results" / "occlusion_dm_results.json"
            ),
        )
    else:
        if not args.vg_ckpt:
            raise ValueError("Either --vg_ckpt or --dm_ckpt must be provided")
        results = run_occlusion_comparison(
            config_path=args.config,
            baseline_ckpt=args.baseline_ckpt,
            vg_ckpt=args.vg_ckpt,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            n_mppi_samples=args.n_mppi_samples,
            occlusion_noise_std=args.occlusion_noise_std,
            output_path=args.output or str(
                Path(__file__).parent.parent / "results" / "occlusion_results.json"
            ),
        )

    print("\n" + "="*60)
    print("OCCLUSION COMPARISON RESULTS")
    print("="*60)
    for condition, data in results.items():
        print(f"  {condition:30s}: {data['success_rate']:.3f} ({sum(data['successes'])}/{data['n_envs']})")
    print("="*60)

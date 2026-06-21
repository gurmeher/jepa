"""
Value-Guided JEPA Training.

Adds IQL value-shaping loss (Destrade et al. 2025, arXiv:2601.00844) on top of
the standard PLDM encoder/predictor architecture. This is our addition to PLDM;
the base PLDM code (pldm_repo/) is not modified for research purposes.

Training modes:
  --variant euclidean  : V(s,g) = -||E(s)-E(g)||², τ=0.80, γ=0.98 (paper hyperparams)
  --variant quasi      : uses learned asymmetric distance (approximation — not exact
                         Wang et al. 2022 quasimetric; see quasi_distance note in
                         value_guided_loss.py)

Usage:
  cd pldm_repo
  ../venv/bin/python ../extensions/value_guided_train.py \
    --base_config /path/to/baseline_mac.yaml \
    --variant euclidean \
    --vf_coeff 1.0 \
    --steps 5
"""

import sys
import os
import copy
import argparse
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import torch
import numpy as np
from tqdm.auto import tqdm

# Add pldm_repo to path
PLDM_REPO = Path(__file__).parent.parent / "pldm_repo"
sys.path.insert(0, str(PLDM_REPO))

import pldm.mac_compat  # noqa — routes .cuda() to MPS/CPU on Mac
from pldm.mac_compat import DEVICE

from pldm.train import TrainConfig, Trainer
from pldm.configs import ConfigBase, omegaconf_parse_files_vals

sys.path.insert(0, str(Path(__file__).parent))
from value_guided_loss import iql_value_loss, LearnedQuasiDistance, quasi_value


# ── Helpers ────────────────────────────────────────────────────────────────────

def encode_obs(backbone, obs: torch.Tensor) -> torch.Tensor:
    """Run backbone on (batch, C, H, W) images, return (batch, repr_dim) encodings."""
    return backbone(obs.to(DEVICE)).encodings


@torch.no_grad()
def update_ema(ema_backbone, backbone, decay: float = 0.995):
    """Exponential moving average update of target encoder (EMA = θ̄)."""
    for ema_p, p in zip(ema_backbone.parameters(), backbone.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def sample_goals_hindsight(states: torch.Tensor, n_goals: int = 4) -> torch.Tensor:
    """
    Hindsight goal relabeling: sample `n_goals` random future states from each
    trajectory as goals. This is the standard HER approach for offline data.

    Args:
        states: (T, B, C, H, W) sequence of observations (time-first)
        n_goals: how many goals to sample per batch element

    Returns:
        (B*n_goals, C, H, W) goal observations
    """
    T, B, C, H, W = states.shape
    # Sample random timesteps as goals (including s_T, the terminal state)
    goal_indices = torch.randint(0, T, (B * n_goals,))
    batch_indices = torch.arange(B).repeat_interleave(n_goals)
    goals = states[goal_indices, batch_indices]  # (B*n_goals, C, H, W)
    return goals


# ── Value-Guided Trainer ───────────────────────────────────────────────────────

class ValueGuidedTrainer:
    """
    Wraps PLDM's Trainer and adds the IQL value-shaping loss.

    The PLDM training loop runs unchanged; we add L_VF after each batch
    with a separate backward pass and optimizer step on the encoder only
    (or jointly, depending on `joint` flag).

    DESIGN: We add L_VF as a joint loss (L_pred + vf_coeff * L_VF) in one
    optimizer step. The "Sep" variant (train encoder first, then predictor)
    is not implemented here — would require two-stage training.
    """

    def __init__(
        self,
        base_config_path: str,
        variant: str = "euclidean",
        vf_coeff: float = 1.0,
        n_goals: int = 4,
        ema_decay: float = 0.995,
        goal_reach_eps: float = 0.1,
        goal_noise_std: float = 0.0,
        vf_warmup_epochs: int = 0,
        epochs: Optional[int] = None,
        output_dir: Optional[str] = None,
        load_checkpoint: Optional[str] = None,
    ):
        # ── Load base PLDM config and build trainer ─────────────────────────
        # Use omegaconf_parse_files_vals (not parse_from_file) to correctly
        # handle enum fields like DatasetType.Wall
        cfg = omegaconf_parse_files_vals(TrainConfig, [base_config_path], [])
        if epochs is not None:
            cfg.epochs = epochs
        if output_dir is not None:
            cfg.output_dir = output_dir
        cfg.wandb = False
        cfg.compile_model = False
        if load_checkpoint:
            cfg.load_checkpoint_path = load_checkpoint

        self.cfg = cfg
        self.variant = variant
        self.vf_coeff = vf_coeff
        self.n_goals = n_goals
        self.ema_decay = ema_decay
        self.goal_reach_eps = goal_reach_eps
        self.goal_noise_std = goal_noise_std
        self.vf_warmup_epochs = vf_warmup_epochs

        # IQL hyperparams (exact from paper)
        if variant == "euclidean":
            self.tau = 0.80
            self.gamma = 0.98
        elif variant == "quasi":
            self.tau = 0.60
            self.gamma = 0.93
        else:
            raise ValueError(f"Unknown variant: {variant}. Choose 'euclidean' or 'quasi'.")

        # ── Build PLDM trainer (handles data loading, model, optimizer) ─────
        print(f"Building PLDM trainer for variant='{variant}'...")
        self.trainer = Trainer(cfg)
        self.model = self.trainer.model
        self.backbone = self.model.level1.backbone

        # ── Create EMA target encoder (θ̄) ──────────────────────────────────
        self.target_backbone = copy.deepcopy(self.backbone)
        for p in self.target_backbone.parameters():
            p.requires_grad = False
        print("EMA target encoder created.")

        # ── Quasi-distance module (if applicable) ───────────────────────────
        if variant == "quasi":
            repr_dim = self.backbone.output_dim
            # DESIGN DECISION: using learned asymmetric MLP, not exact Wang et al. 2022
            self.quasi_dist = LearnedQuasiDistance(repr_dim).to(DEVICE)
            self.optimizer = torch.optim.Adam(
                list(self.model.parameters()) + list(self.quasi_dist.parameters()),
                lr=cfg.base_lr,
            )
            print("NOTE: quasi-distance is an MLP approximation, NOT the exact Wang et al. quasimetric.")
        else:
            self.quasi_dist = None
            # Use same optimizer as PLDM for joint training
            # (We will hook into the existing optimizer)

        # ── Output setup ────────────────────────────────────────────────────
        self.output_root = Path(cfg.output_root) / cfg.output_dir
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.results_log = []

    def compute_vf_loss(
        self,
        s_t: torch.Tensor,
        s_tp1: torch.Tensor,
        goals: torch.Tensor,
        goal_noise_std: float = 0.0,
    ) -> torch.Tensor:
        """
        Compute L_VF for a batch. Encodes observations via backbone.

        Args:
            s_t:    (batch, C, H, W) current observations
            s_tp1:  (batch, C, H, W) next observations
            goals:  (n_goals, C, H, W) goal observations
            goal_noise_std: if > 0, corrupt goal latent with Gaussian noise (same std
                            as eval occlusion). One noise sample per goal, shared across
                            current and target to keep the Bellman pair consistent:
                            V(s_t, g̃) = -1 + γ·V̄(s_{t+1}, g̃) where g̃ = g + ε.
        """
        B = s_t.shape[0]
        n_goals = goals.shape[0]
        D = self.backbone.output_dim

        # Encode current and next states (gradient flows through these)
        z_t = encode_obs(self.backbone, s_t)      # (B, D)
        z_g = encode_obs(self.backbone, goals).detach()  # (n_goals, D), no grad on goals

        # Encode next state with target (stop-gradient)
        with torch.no_grad():
            z_tp1 = encode_obs(self.target_backbone, s_tp1)  # (B, D)
            z_g_tgt = encode_obs(self.target_backbone, goals)  # (n_goals, D)

        # Goal noise augmentation: same noise instance for z_g and z_g_tgt so the
        # Bellman pair (s_t, g̃) and (s_{t+1}, g̃) see the same corrupted goal.
        if goal_noise_std > 0.0:
            noise = torch.randn_like(z_g) * goal_noise_std
            z_g = z_g + noise
            z_g_tgt = z_g_tgt + noise

        # Broadcast: (B, n_goals, D)
        z_t_exp = z_t.unsqueeze(1).expand(-1, n_goals, -1)
        z_tp1_exp = z_tp1.unsqueeze(1).expand(-1, n_goals, -1)
        z_g_exp = z_g.unsqueeze(0).expand(B, -1, -1)
        z_g_tgt_exp = z_g_tgt.unsqueeze(0).expand(B, -1, -1)

        flat = lambda x: x.reshape(B * n_goals, D)

        if self.variant == "euclidean":
            # V_θ(s,g) = -||E(s) - E(g)||²
            v_current = -(flat(z_t_exp) - flat(z_g_exp)).pow(2).sum(-1)      # (B*N,)
            v_next    = -(flat(z_tp1_exp) - flat(z_g_tgt_exp)).pow(2).sum(-1) # (B*N,)
        else:
            # V_θ(s,g) = -d_quasi(E(s), E(g))
            v_current = -self.quasi_dist(flat(z_t_exp), flat(z_g_exp))
            with torch.no_grad():
                v_next = -self.quasi_dist(flat(z_tp1_exp), flat(z_g_tgt_exp))

        # Reward: -1 everywhere except at goal (sparse reaching cost)
        # DESIGN DECISION: use latent distance threshold since exact equality
        # is measure-zero in continuous latent space (not specified in paper)
        z_dist_sq = (flat(z_t_exp) - flat(z_g_exp)).detach().pow(2).sum(-1)
        reward = torch.where(
            z_dist_sq < self.goal_reach_eps ** 2,
            torch.zeros_like(v_current),
            -torch.ones_like(v_current),
        )

        td_error = reward + self.gamma * v_next - v_current

        # L²_τ(x) = |τ - 1_{x<0}| · x²  (Eq. 1, Destrade et al. 2025)
        weight = torch.where(
            td_error < 0,
            torch.full_like(td_error, self.tau),
            torch.full_like(td_error, 1.0 - self.tau),
        )
        loss = (weight * td_error.pow(2)).mean()
        return loss

    def train(self):
        """
        Joint training: alternates between PLDM's step and VF loss step.
        Runs PLDM's data loader; hooks VF loss after each batch.
        """
        from pldm.optimizers.schedulers import Scheduler, LRSchedule
        from pldm.optimizers.optimizer_factory import OptimizerFactory
        from pldm.data.utils import get_optional_fields

        print(f"\n=== Value-Guided JEPA Training (variant={self.variant}) ===")
        print(f"τ={self.tau}, γ={self.gamma}, vf_coeff={self.vf_coeff}")
        print(f"Output: {self.output_root}\n")

        trainer = self.trainer
        step = 0

        # Create optimizer (mirrors what Trainer.train() does)
        optimizer = OptimizerFactory(
            model=self.model,
            optimizer_type=trainer.config.optimizer_type,
            base_lr=trainer.config.base_lr,
        ).create_optimizer()

        # Build scheduler
        scheduler = Scheduler(
            schedule=trainer.config.optimizer_schedule,
            base_lr=trainer.config.base_lr,
            data_loader=trainer.ds,
            epochs=trainer.config.epochs,
            optimizer=optimizer,
        )

        all_losses = []

        def effective_vf_coeff(epoch):
            """Linear warmup: λ=0 for warmup_epochs, then ramps to target over next warmup_epochs."""
            w = self.vf_warmup_epochs
            if w == 0 or epoch >= 2 * w:
                return self.vf_coeff
            if epoch < w:
                return 0.0
            return self.vf_coeff * (epoch - w) / w

        ckpt_path = self.output_root / f"vg_{self.variant}_final.ckpt"

        for epoch in tqdm(range(trainer.epoch, trainer.config.epochs + 1), desc="Epoch"):
            epoch_losses = []
            lam = effective_vf_coeff(epoch)

            for batch_step, batch in tqdm(
                enumerate(trainer.ds), desc="Batch", leave=False
            ):
                # ── Standard PLDM forward+backward ──────────────────────────
                s = batch.states.cuda().transpose(0, 1)   # (T, B, C, H, W)
                a = batch.actions.cuda().transpose(0, 1)  # (T-1, B, A)

                optional_fields = get_optional_fields(batch, device=s.device)

                lr = scheduler.adjust_learning_rate(step)
                optimizer.zero_grad()

                forward_result = trainer.model.forward_posterior(s, a, **optional_fields)
                loss_infos = [
                    objective(batch, [forward_result.level1])
                    for objective in trainer.objectives_l1
                ]
                pred_loss = sum(info.total_loss for info in loss_infos)

                # ── VF loss ─────────────────────────────────────────────────
                T, B = s.shape[0], s.shape[1]

                s_t_flat   = s[:-1].contiguous().reshape(-1, *s.shape[2:])
                s_tp1_flat = s[1:].contiguous().reshape(-1, *s.shape[2:])
                goals = sample_goals_hindsight(s, n_goals=self.n_goals).contiguous()

                vf_loss = self.compute_vf_loss(s_t_flat, s_tp1_flat, goals,
                                               goal_noise_std=self.goal_noise_std)

                total_loss = pred_loss + lam * vf_loss
                total_loss.backward()

                optimizer.step()

                # ── Update EMA target encoder (θ̄) ───────────────────────────
                update_ema(self.target_backbone, self.backbone, decay=self.ema_decay)
                trainer.model.update_ema()

                step += 1
                epoch_losses.append({
                    "pred_loss": float(pred_loss),
                    "vf_loss": float(vf_loss),
                    "total_loss": float(total_loss),
                    "lam": lam,
                })

            avg = {k: np.mean([x[k] for x in epoch_losses]) for k in epoch_losses[0]}
            print(f"Epoch {epoch} (λ={lam:.5f}): pred={avg['pred_loss']:.4f} vf={avg['vf_loss']:.4f} total={avg['total_loss']:.4f}")
            all_losses.append({"epoch": epoch, "lam": lam, **avg})

            # Save after every epoch so a hard kill always leaves a usable checkpoint
            torch.save({
                "model_state_dict": trainer.model.state_dict(),
                "target_backbone_state_dict": self.target_backbone.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "step": step,
                "sample_step": step * self.cfg.data.offline_wall_config.batch_size,
                "variant": self.variant,
                "vf_coeff": self.vf_coeff,
                "lam": lam,
            }, ckpt_path)

        print(f"\nFinal checkpoint: {ckpt_path}")

        # ── Save loss log ───────────────────────────────────────────────────
        log_path = self.output_root / f"vg_{self.variant}_losses.json"
        with open(log_path, "w") as f:
            json.dump(all_losses, f, indent=2)

        return all_losses


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Value-Guided JEPA Training")
    p.add_argument("--base_config", type=str, required=True,
                   help="Path to baseline_mac.yaml")
    p.add_argument("--variant", choices=["euclidean", "quasi"], default="euclidean")
    p.add_argument("--vf_coeff", type=float, default=1.0,
                   help="Weight for VF loss (λ in L_total = L_pred + λ*L_VF)")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override number of epochs")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Override output directory name")
    p.add_argument("--load_checkpoint", type=str, default=None,
                   help="Initialize from this checkpoint")
    p.add_argument("--n_goals", type=int, default=4,
                   help="Number of hindsight goals per batch element")
    p.add_argument("--goal_noise_std", type=float, default=0.0,
                   help="Std of Gaussian noise added to goal latent during VF training (matches eval occlusion)")
    p.add_argument("--vf_warmup_epochs", type=int, default=0,
                   help="λ=0 for first N epochs, linear ramp to target λ over next N epochs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    trainer = ValueGuidedTrainer(
        base_config_path=args.base_config,
        variant=args.variant,
        vf_coeff=args.vf_coeff,
        n_goals=args.n_goals,
        goal_noise_std=args.goal_noise_std,
        vf_warmup_epochs=args.vf_warmup_epochs,
        epochs=args.epochs,
        output_dir=args.output_dir or f"vg_{args.variant}",
        load_checkpoint=args.load_checkpoint,
    )
    losses = trainer.train()

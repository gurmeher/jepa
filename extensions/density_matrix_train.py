"""
Density Matrix JEPA (Phase 4 — stretch goal).

Inspired by quantum-ML approaches to world models. Instead of encoding states as
point vectors z ∈ ℝ^d, we encode them as 8×8 positive semi-definite density matrices
ρ ∈ ℝ^{8×8} with Tr(ρ)=1. This provides a richer representational structure:
rank-1 matrices correspond to "certain" states (pure states), while higher-rank
matrices represent uncertainty/mixture over possible interpretations.

Scale: 8-dim density matrix (64-dim flattened), matching UWM-JEPA paper's
reported system dim=8, env dim=2 (action space is already 2D).

Design:
  - Backbone is FROZEN (loaded from baseline checkpoint)
  - Only DensityMatrixHead is trained (512 → Cholesky → 8×8 PSD)
  - Loss: IQL with quantum trace fidelity V(s,g) = Tr(ρ_s · ρ_g)
  - Predictor dynamics unchanged (still 512-dim)
  - Planning: predictor rolls out in 512-dim; DM head projects to 64-dim for cost

Why freeze backbone:
  - Predictor was trained assuming 512-dim backbone representations
  - Finetuning backbone would break predictor compatibility
  - DM head as add-on is testable without retraining the full system

Limitations (honest):
  - True quantum fidelity F(ρ,σ)=Tr(√(√ρ·σ·√ρ)) is expensive; we use Tr(ρ·σ) instead
    (the Hilbert-Schmidt inner product), which is a valid similarity measure but not
    the exact quantum fidelity
  - Rank-8 DMs provide more expressiveness than rank-1 (vector), but with only 36
    Cholesky parameters vs 512 backbone dims, information is highly compressed
  - No joint training between backbone and DM head means the DM head cannot
    reshape the backbone's feature space

Usage:
  cd pldm_repo
  ../venv/bin/python ../extensions/density_matrix_train.py \\
    --base_config ../configs/baseline_mac.yaml \\
    --baseline_ckpt ../checkpoints/baseline/epoch=5_sample_step=28672.ckpt \\
    --output_dir ../checkpoints/dm_jepa \\
    --epochs 5
"""

import sys
import copy
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm

PLDM_REPO = Path(__file__).parent.parent / "pldm_repo"
sys.path.insert(0, str(PLDM_REPO))

import pldm.mac_compat  # noqa
from pldm.mac_compat import DEVICE
from pldm.train import TrainConfig, Trainer
from pldm.configs import omegaconf_parse_files_vals


# ── Density Matrix Head ────────────────────────────────────────────────────────

class DensityMatrixHead(nn.Module):
    """
    Projects backbone encodings (512-dim) to 8×8 positive semi-definite
    density matrices via Cholesky factorization.

    Output: flattened density matrix (64-dim), unit trace.

    Why Cholesky: parameterizing PSD matrices directly is hard. Cholesky
    L s.t. ρ = LL^T / Tr(LL^T) guarantees PSD and unit trace by construction.
    """

    def __init__(self, input_dim: int = 512, dm_dim: int = 8):
        super().__init__()
        self.dm_dim = dm_dim
        self.chol_size = dm_dim * (dm_dim + 1) // 2  # 36 for dm_dim=8

        self.proj = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, self.chol_size),
        )

        self._tril_idx = torch.tril_indices(dm_dim, dm_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (batch, input_dim)
        returns: (batch, dm_dim^2) flattened unit-trace PSD density matrix
        """
        B = z.shape[0]
        chol_params = self.proj(z)  # (B, 36)

        tril_idx = self._tril_idx.to(z.device)
        L = torch.zeros(B, self.dm_dim, self.dm_dim, device=z.device, dtype=z.dtype)
        L[:, tril_idx[0], tril_idx[1]] = chol_params

        # Ensure positive diagonal for PSD (abs + small eps)
        diag_mask = torch.eye(self.dm_dim, device=z.device, dtype=torch.bool)
        diag_vals = L[:, diag_mask]
        L[:, diag_mask] = diag_vals.abs() + 1e-4

        # ρ = LL^T
        rho = torch.bmm(L, L.transpose(-1, -2))  # (B, 8, 8)

        # Normalize to unit trace
        trace = rho.diagonal(dim1=-1, dim2=-2).sum(-1)  # (B,)
        rho = rho / (trace.unsqueeze(-1).unsqueeze(-1) + 1e-8)

        return rho.reshape(B, -1)  # (B, 64)


# ── Quantum Fidelity Value Function ───────────────────────────────────────────

def trace_fidelity(rho_flat: torch.Tensor, sigma_flat: torch.Tensor) -> torch.Tensor:
    """
    Hilbert-Schmidt inner product: Tr(ρ·σ) — approximation to quantum fidelity.

    For unit-trace PSD matrices, this equals the Frobenius inner product:
      Tr(ρ·σ) = vec(ρ)·vec(σ)

    True quantum fidelity F(ρ,σ) = Tr(√(√ρ·σ·√ρ)) is more expensive.
    We use Tr(ρ·σ) which is the squared fidelity for pure states and a valid
    similarity measure for mixed states.

    Args:
        rho_flat, sigma_flat: (batch, dm_dim^2) flattened density matrices
    Returns:
        (batch,) fidelity values in [0, 1]
    """
    return (rho_flat * sigma_flat).sum(-1)


def dm_iql_loss(
    rho_t: torch.Tensor,
    rho_tp1_tgt: torch.Tensor,
    rho_g: torch.Tensor,
    rho_g_tgt: torch.Tensor,
    tau: float = 0.80,
    gamma: float = 0.98,
    goal_reach_threshold: float = 0.90,
) -> torch.Tensor:
    """
    IQL value loss using quantum trace fidelity as the value function.

    V(s,g) = Tr(ρ_s · ρ_g)  — high when states are "similar" (high fidelity)
    reward = 0 if Tr(ρ_s·ρ_g) > threshold (goal reached), else -1
    TD error = reward + γ·V̄(s_{t+1},g) - V(s_t,g)
    L = |τ - 1_{δ<0}| · δ²

    Args:
        rho_t:      (batch, 64) current state DM (grad flows)
        rho_tp1_tgt: (batch, 64) next state DM from target head (no grad)
        rho_g:      (n_goals, 64) goal DM (no grad for goal)
        rho_g_tgt:  (n_goals, 64) goal DM from target head (no grad)
        tau: IQL asymmetric weight (0.80 from paper)
        gamma: discount factor (0.98 from paper)
    """
    B = rho_t.shape[0]
    G = rho_g.shape[0]

    # Broadcast: (B*G, 64)
    rho_t_exp = rho_t.unsqueeze(1).expand(-1, G, -1).reshape(B * G, -1)
    rho_tp1_exp = rho_tp1_tgt.unsqueeze(1).expand(-1, G, -1).reshape(B * G, -1)
    rho_g_exp = rho_g.unsqueeze(0).expand(B, -1, -1).reshape(B * G, -1)
    rho_g_tgt_exp = rho_g_tgt.unsqueeze(0).expand(B, -1, -1).reshape(B * G, -1)

    v_current = trace_fidelity(rho_t_exp, rho_g_exp)          # (B*G,), grad
    with torch.no_grad():
        v_next = trace_fidelity(rho_tp1_exp, rho_g_tgt_exp)   # (B*G,), no grad

    # Reward: 0 at goal (high fidelity), -1 elsewhere
    reward = torch.where(
        v_current.detach() > goal_reach_threshold,
        torch.zeros_like(v_current),
        -torch.ones_like(v_current),
    )

    td_error = reward + gamma * v_next - v_current

    weight = torch.where(
        td_error < 0,
        torch.full_like(td_error, tau),
        torch.full_like(td_error, 1.0 - tau),
    )
    return (weight * td_error.pow(2)).mean()


# ── Training ───────────────────────────────────────────────────────────────────

def train_dm_head(
    base_config_path: str,
    baseline_ckpt: str,
    output_dir: str,
    dm_dim: int = 8,
    epochs: int = 5,
    tau: float = 0.80,
    gamma: float = 0.98,
    ema_decay: float = 0.995,
    n_goals: int = 4,
    lr: float = 3e-4,
) -> str:
    """
    Train DensityMatrixHead on frozen baseline backbone.
    Returns path to saved DM head checkpoint.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load baseline trainer (for data + model)
    cfg = omegaconf_parse_files_vals(TrainConfig, [base_config_path], [
        f"load_checkpoint_path={baseline_ckpt}",
        f"output_dir=dm_jepa_tmp",
        "eval_only=true",  # don't start training loop
    ])
    cfg.wandb = False
    cfg.compile_model = False
    trainer = Trainer(cfg)

    backbone = trainer.model.level1.backbone
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    print(f"Backbone frozen: {sum(p.numel() for p in backbone.parameters())} params (no grad)")

    # Build DM head + EMA target
    input_dim = backbone.output_dim
    dm_head = DensityMatrixHead(input_dim=input_dim, dm_dim=dm_dim).to(DEVICE)
    dm_head_target = copy.deepcopy(dm_head)
    for p in dm_head_target.parameters():
        p.requires_grad = False

    n_dm_params = sum(p.numel() for p in dm_head.parameters())
    print(f"DM head params: {n_dm_params} (trainable)")
    print(f"DM dim: {dm_dim}×{dm_dim} = {dm_dim**2}-dim flattened")

    optimizer = torch.optim.Adam(dm_head.parameters(), lr=lr)

    from pldm.data.utils import get_optional_fields

    losses_log = []

    for epoch in tqdm(range(1, epochs + 1), desc="DM Epoch"):
        epoch_losses = []

        for batch in tqdm(trainer.ds, desc="Batch", leave=False):
            s = batch.states.cuda().transpose(0, 1)  # (T, B, C, H, W)
            T, B = s.shape[0], s.shape[1]

            # Encode all timesteps with frozen backbone
            with torch.no_grad():
                s_flat = s.reshape(T * B, *s.shape[2:])
                enc_flat = backbone(s_flat).encodings  # (T*B, 512)
                enc = enc_flat.reshape(T, B, -1)       # (T, B, 512)

            # s_t and s_{t+1} encodings
            enc_t   = enc[:-1].reshape((T-1)*B, -1)  # ((T-1)*B, 512)
            enc_tp1 = enc[1:].reshape((T-1)*B, -1)   # ((T-1)*B, 512)

            # Sample hindsight goals from this batch
            goal_indices = torch.randint(0, T, (B * n_goals,))
            batch_indices = torch.arange(B, device=s.device).repeat_interleave(n_goals)
            enc_g = enc[goal_indices, batch_indices]  # (B*n_goals, 512)

            optimizer.zero_grad()

            # DM head forward (grad enabled for rho_t)
            rho_t = dm_head(enc_t)       # ((T-1)*B, 64)

            with torch.no_grad():
                rho_tp1_tgt = dm_head_target(enc_tp1)  # ((T-1)*B, 64)
                rho_g       = dm_head_target(enc_g)    # (B*n_goals, 64)
                rho_g_tgt   = dm_head_target(enc_g)    # same for goals

            # Need to broadcast: rho_t is ((T-1)*B, 64) but goals are (B*n_goals, 64)
            # Simplify: take only the B first timestep encodings for the IQL loss
            # (use t=0 as current state for cleaner batching)
            rho_t_b = dm_head(enc[0])          # (B, 64) — first timestep
            with torch.no_grad():
                rho_tp1_b = dm_head_target(enc[1])  # (B, 64) — second timestep

            loss = dm_iql_loss(
                rho_t=rho_t_b,
                rho_tp1_tgt=rho_tp1_b,
                rho_g=rho_g,
                rho_g_tgt=rho_g,
                tau=tau,
                gamma=gamma,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(dm_head.parameters(), 1.0)
            optimizer.step()

            # EMA update of target
            with torch.no_grad():
                for ema_p, p in zip(dm_head_target.parameters(), dm_head.parameters()):
                    ema_p.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            epoch_losses.append(float(loss))

        avg_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch}: dm_loss={avg_loss:.6f}")
        losses_log.append({"epoch": epoch, "dm_loss": avg_loss})

    # Save DM head checkpoint
    ckpt_path = output_path / "dm_head.pt"
    torch.save({
        "dm_head_state_dict": dm_head.state_dict(),
        "dm_dim": dm_dim,
        "input_dim": input_dim,
        "tau": tau,
        "gamma": gamma,
        "epochs": epochs,
    }, ckpt_path)
    print(f"DM head saved: {ckpt_path}")

    loss_path = output_path / "dm_losses.json"
    with open(loss_path, "w") as f:
        json.dump(losses_log, f, indent=2)

    return str(ckpt_path)


def load_dm_head(ckpt_path: str) -> DensityMatrixHead:
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    head = DensityMatrixHead(
        input_dim=ckpt["input_dim"],
        dm_dim=ckpt["dm_dim"],
    ).to(DEVICE)
    head.load_state_dict(ckpt["dm_head_state_dict"])
    head.eval()
    return head


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_config", required=True)
    p.add_argument("--baseline_ckpt", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dm_dim", type=int, default=8)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_dm_head(
        base_config_path=args.base_config,
        baseline_ckpt=args.baseline_ckpt,
        output_dir=args.output_dir,
        dm_dim=args.dm_dim,
        epochs=args.epochs,
        lr=args.lr,
    )

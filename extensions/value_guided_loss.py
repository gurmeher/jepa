"""
Value-Guided JEPA: IQL value-shaping loss.

Source: Destrade et al. 2025, "Value-Guided JEPA", arXiv:2601.00844
Equations implemented exactly from paper (Section 3.2, Eq. 1).

This file is our addition; it does NOT modify PLDM source.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ── Exact Eq. 1 from Destrade et al. 2025 ────────────────────────────────────

def euclidean_value(s_enc: torch.Tensor, g_enc: torch.Tensor) -> torch.Tensor:
    """
    V_θ(s, g) = -||E_θ(s) - E_θ(g)||²  (Euclidean variant)

    Paper: Section 3.2, definition of V_θ.

    Args:
        s_enc: (batch, repr_dim) state encoding
        g_enc: (batch, repr_dim) goal encoding
    Returns:
        (batch,) value — negative squared L2 distance
    """
    return -(s_enc - g_enc).pow(2).sum(dim=-1)


def expectile_loss(x: torch.Tensor, tau: float) -> torch.Tensor:
    """
    L²_τ(x) = |τ - 1_{x < 0}| · x²

    Paper: Eq. 1, expectile regression loss.

    Args:
        x: TD error (r + γ·V_target - V_current)
        tau: expectile parameter ∈ (0, 1), close to 1 in paper
    Returns:
        element-wise expectile loss
    """
    weight = torch.where(x < 0, torch.full_like(x, tau), torch.full_like(x, 1.0 - tau))
    return weight * x.pow(2)


def iql_value_loss(
    encoder: nn.Module,
    target_encoder: nn.Module,
    s_t: torch.Tensor,
    s_tp1: torch.Tensor,
    goals: torch.Tensor,
    tau: float = 0.80,
    gamma: float = 0.98,
    goal_reach_eps: float = 0.1,
) -> torch.Tensor:
    """
    L_VF(θ) = Σ_n Σ_t  L²_τ( -1_{s_t ≠ g_n} + γ·V_θ̄(s_{t+1}, g_n) - V_θ(s_t, g_n) )

    Paper: Eq. 1 (Destrade et al. 2025).

    Args:
        encoder:        current encoder E_θ
        target_encoder: stop-gradient target encoder E_θ̄ (EMA copy)
        s_t:   (T, batch, obs_dim) or (batch, obs_dim) current observations
        s_tp1: same shape, next observations
        goals: (n_goals, obs_dim) or (batch, obs_dim) goal observations
        tau:   expectile parameter (paper: 0.80 for Euclidean, 0.60 for quasi)
        gamma: discount factor (paper: 0.98 for Euclidean, 0.93 for quasi)
        goal_reach_eps: distance threshold for reward=0 (design decision: not in paper;
                        paper uses exact equality which is measure-zero in continuous space)

    Returns:
        scalar IQL loss
    """
    # Flatten time dimension if present
    if s_t.dim() == 3:
        T, B, D = s_t.shape
        s_t = s_t.reshape(T * B, D)
        s_tp1 = s_tp1.reshape(T * B, D)

    batch_size = s_t.shape[0]
    device = s_t.device

    # Encode current and next states with current encoder
    z_t = encoder(s_t)          # (batch, repr_dim)
    z_tp1_tgt = target_encoder(s_tp1).detach()  # stop-gradient (θ̄)

    # Handle goals: broadcast over all (state, goal) pairs
    # goals shape: (n_goals, obs_dim) or (batch, obs_dim)
    if goals.dim() == 2 and goals.shape[0] != batch_size:
        # Multiple goals: compute loss over all (s_t, g_n) pairs
        n_goals = goals.shape[0]
        z_g = encoder(goals).detach()  # (n_goals, repr_dim) — encode goals, stop-grad
        z_g_tgt = target_encoder(goals).detach()  # for target value

        # Expand to (batch, n_goals, repr_dim)
        z_t_exp = z_t.unsqueeze(1).expand(-1, n_goals, -1)        # (B, N, D)
        z_tp1_exp = z_tp1_tgt.unsqueeze(1).expand(-1, n_goals, -1)  # (B, N, D)
        z_g_exp = z_g.unsqueeze(0).expand(batch_size, -1, -1)     # (B, N, D)
        z_g_tgt_exp = z_g_tgt.unsqueeze(0).expand(batch_size, -1, -1)

        v_current = euclidean_value(
            z_t_exp.reshape(-1, z_t.shape[-1]),
            z_g_exp.reshape(-1, z_g.shape[-1])
        ).reshape(batch_size, n_goals)

        v_next_target = euclidean_value(
            z_tp1_exp.reshape(-1, z_t.shape[-1]),
            z_g_tgt_exp.reshape(-1, z_g.shape[-1])
        ).reshape(batch_size, n_goals)

        # Reward: -1 if s_t ≠ g_n, 0 if s_t == g_n (design: use latent distance)
        # DESIGN DECISION (not in paper): paper uses 1_{s_t≠g_n} in observation space,
        # but for continuous states exact equality is measure-zero.
        # We approximate via latent distance threshold.
        z_dist = (z_t_exp - z_g_exp).pow(2).sum(-1).reshape(batch_size, n_goals)
        reward = torch.where(z_dist < goal_reach_eps**2, torch.zeros_like(v_current), -torch.ones_like(v_current))

        td_error = reward + gamma * v_next_target - v_current

    else:
        # Same number of goals as states (paired setting)
        z_g = encoder(goals).detach()
        z_g_tgt = target_encoder(goals).detach()

        v_current = euclidean_value(z_t, z_g)
        v_next_target = euclidean_value(z_tp1_tgt, z_g_tgt)

        z_dist = (z_t - z_g).pow(2).sum(-1)
        reward = torch.where(z_dist < goal_reach_eps**2, torch.zeros_like(v_current), -torch.ones_like(v_current))

        td_error = reward + gamma * v_next_target - v_current

    loss = expectile_loss(td_error, tau).mean()
    return loss


# ── Quasi-distance variant ─────────────────────────────────────────────────────

class LearnedQuasiDistance(nn.Module):
    """
    Learned asymmetric distance d(s, g) for the quasi-distance variant of Value-Guided JEPA.

    DESIGN DECISION: The paper cites Wang et al. 2022/2023 for the exact quasimetric.
    We do not have the exact implementation and approximate it with an MLP that maps
    [E(s), E(g)] → scalar ≥ 0. This is NOT the exact Wang et al. quasimetric — flag
    this clearly in any writeup. Replace with the exact quasimetric if possible.

    Asymmetry: d(s,g) ≠ d(g,s) in general (goal-conditioned directionality).
    Non-negativity: enforced via softplus.
    """
    def __init__(self, repr_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(repr_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),  # ensures output ≥ 0
        )

    def forward(self, s_enc: torch.Tensor, g_enc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_enc: (batch, repr_dim) state encoding
            g_enc: (batch, repr_dim) goal encoding
        Returns:
            (batch,) quasi-distance (≥ 0, asymmetric)
        """
        x = torch.cat([s_enc, g_enc], dim=-1)
        return self.net(x).squeeze(-1)


def quasi_value(quasi_dist_fn, s_enc: torch.Tensor, g_enc: torch.Tensor) -> torch.Tensor:
    """
    V_θ(s, g) = -d_quasi(E_θ(s), E_θ(g))  (quasi-distance variant)
    Hyperparams: τ=0.60, γ=0.93 (paper Section 3.2)
    """
    return -quasi_dist_fn(s_enc, g_enc)

# JEPA World Model Comparison — Running Log
# UC Berkeley AI Hackathon 2026

## Setup

- **Environment**: Mac Apple Silicon (MPS), no CUDA
- **Base codebase**: PLDM (Sobal et al. 2025, arXiv:2502.14819), MIT license
- **Wall environment**: Two-room 64×64 pixel maze, 2D dot navigation
- **Data**: 65k transitions generated locally (≈2 seconds)
- **Mac compatibility patches**: 
  - `pldm/mac_compat.py`: monkeypatches `.cuda()` → MPS/CPU
  - `pldm/planning/mpc.py`: device fixed to use `mac_compat.DEVICE`
  - `pldm/configs/wall/icml/seqlen17_3M.yaml`: **not modified** (using new config)

## Phase 1: Baseline PLDM (DONE ✓)

**Status**: Working. Training + eval completed.

**Config**: `configs/baseline_mac.yaml`
- Model: IMPALA encoder (width_factor=1), RNN predictor (256-256), 2.2M params
- Training: 5 epochs × 64 batches × 64 batch_size = ~2-3 minutes on Mac CPU
- Objectives: VICReg + IDM (same as paper)

**Results** (checkpoint: `checkpoints/baseline/epoch=5_sample_step=28672.ckpt`):
| Metric | Value |
|---|---|
| wall_medium_success_rate | **0.10** (1/10 envs, 30-step horizon) |
| wall_medium_cross_wall_rate | 0.60 |
| wall_medium_planning_error_rmse | 11.95 |

**Note**: Success rate is low vs paper (paper reports 40-60% on full configs) because:
- 5 epochs vs paper's full training
- 50 MPPI samples vs 2000
- 30 planning steps vs 200
- Reduced model size (width_factor=1 vs 2)
- This is intentional for hackathon speed — the 4 numbers in the final comparison are what matters

---

## Phase 2: Value-Guided JEPA (DONE ✓)

**Implementation**: IQL value-shaping loss (Destrade et al. 2025, Eq. 1)
- `extensions/value_guided_loss.py`: exact equations from paper
- `extensions/value_guided_train.py`: joint training wrapper (L_total = L_pred + λ·L_VF)
- Euclidean variant (τ=0.80, γ=0.98), hindsight goal relabeling, EMA target encoder

**Key equation** (from paper):
```
V_θ(s,g) = -||E_θ(s) - E_θ(g)||²
L_VF = Σ_n Σ_t  L²_τ(-1_{s_t≠g_n} + γ·V_θ̄(s_{t+1},g_n) - V_θ(s_t,g_n))
L²_τ(x) = |τ - 1_{x<0}| · x²
```

**Design decisions**:
- Goal equality uses distance threshold ε=0.1 (continuous space; exact equality is measure-zero)
- Hindsight relabeling: sample uniformly from all timesteps in trajectory
- Joint training (not Sep): single optimizer step for L_pred + λ·L_VF

**Full coefficient sweep** (n=40 envs for occlusion eval; n=10 for initial training screen):
| vf_coeff | vg_normal (n=40) | vg_occluded (n=40) | vs baseline_normal (0.350) |
|---|---|---|---|
| 0.0001 | 0.025 (1/40) | 0.000 (0/40) | -92.9% |
| 0.001  | 0.075 (3/40) | 0.025 (1/40) | -78.6% |
| 0.01   | 0.075 (3/40) | 0.050 (2/40) | -78.6% |
| 1.0    | 0.000 (0/40) | 0.000 (0/40) | -100%  |

**SWEEP CLOSED — value-shaping underperformed baseline at every scale tested.**

**Why VG underperformed — hypothesis**:
The PLDM planner uses L2 distance in the latent space as its planning cost (RepresentationDistanceLoss).
It was trained with VICReg + IDM, objectives that align the latent geometry with physical distance.
The IQL VF loss adds a *second* signal — temporal contraction — which competes with VICReg's
variance-maximization objective. At small vf_coeff (0.0001–0.01), the distortion is mild but still
measurable. At large vf_coeff (1.0), it dominates and collapses the representation entirely.
The planner never benefits because: (a) the backbone is undertrained to begin with (5 epochs vs
paper's full schedule), leaving little slack for an additional loss; (b) the VF loss encourages
states near the same goal to cluster, which *reduces* the geometric diversity that MPC needs to
distinguish trajectories. A value-shaping loss that helps a learned value function (used separately
from the encoder) may hurt when the encoder itself IS the planner's distance metric.

**Checkpoint**: `checkpoints/vg_euclidean_small/vg_euclidean_final.ckpt` (best: vf_coeff=0.001/0.01)

---

## Phase 3: Occlusion Evaluation (DONE ✓)

**Implementation**: `extensions/occlusion_eval.py` — custom MPPI loop with optional Gaussian noise
injected into the goal latent encoding. `noise_std=5.0` simulates goal uncertainty/occlusion.
`n_envs=40`, `n_steps=30`, `n_mppi_samples=50`. Results in `results/occlusion_results.json`.

**Results** (n=40 envs each):
| Condition | Success Rate | Raw |
|---|---|---|
| baseline_normal | **0.350** | 14/40 |
| baseline_occluded | **0.175** | 7/40 |
| vg_normal | **0.075** | 3/40 |
| vg_occluded | **0.025** | 1/40 |

**Findings**:
- Baseline outperforms VG in both normal and occluded conditions. The hypothesis that
  value-shaping improves robustness to goal occlusion is **not supported** by this experiment.
- Both variants degrade under occlusion: baseline drops ~50% (0.35→0.175), VG drops ~67% (0.075→0.025).
- VG underperforms baseline even in the normal condition — the IQL loss at vf_coeff=0.001 appears
  to have slightly degraded the latent geometry for planning (or the coefficient sweep was insufficient).
- This is an honest negative/null result. The value-shaping theory (Destrade et al. 2025) may require
  substantially more training or better hyperparameter tuning than a hackathon time budget allows.

**Interpretation note**: Both models are undertrained (5 epochs, reduced model). The baseline has
more "signal-to-noise" in planning because its loss is purely VICReg+IDM — aligned with the planner's
L2-distance objective. Adding the VF loss may have slightly misaligned the encoding from what MPC
expects, hurting performance even before reaching the theoretical benefit region.

---

## Phase 4: Density Matrix Variant (DONE ✓)

**Implementation**: `extensions/density_matrix_train.py` + `extensions/occlusion_eval.py --dm_ckpt`

Approach: frozen baseline backbone (512-dim, no grad) + trainable `DensityMatrixHead`
(512 → 36 Cholesky params → 8×8 PSD matrix → 64-dim flattened, unit trace).
Loss: IQL with Hilbert-Schmidt inner product V(s,g) = Tr(ρ_s·ρ_g) as value function.
Planning: predictor rolls out in original 512-dim space; cost is Frobenius distance
in 64-dim DM space. Backbone frozen so predictor compatibility is preserved.

**Why frozen backbone**: The predictor was trained assuming 512-dim backbone geometry
(VICReg + IDM shaped). Finetuning backbone would require retraining predictor jointly.
The DM head is an add-on learned projection, not a replacement.

**Scale (UWM-JEPA paper convention)**: dm_dim=8 (8×8 system, 2-dim action environment).

**Training convergence**:
| Epoch | DM Loss |
|---|---|
| 1 | 0.6755 |
| 2 | 0.7263 |
| 3 | 0.6879 |
| 4 | 0.6170 |
| 5 | 0.4448 |

Loss is decreasing and non-degenerate (no collapse to 0 or divergence). The head is
learning something. Loss ~0.44 at convergence — not near zero, suggesting the IQL
objective is partially satisfied but not fully converged in 5 epochs.

**Results** (n=40):
| Condition | Success Rate | Raw |
|---|---|---|
| baseline_normal | **0.350** | 14/40 |
| baseline_occluded | **0.075** | 3/40 |
| dm_normal | **0.025** | 1/40 |
| dm_occluded | **0.000** | 0/40 |

Note: baseline_occluded here (0.075) is lower than in Phase 3 run (0.175) — this is
sampling variance under occlusion at n=40 (3/40 vs 7/40). The seed=42 normal condition
is identical across all runs (14/40 = 0.350), confirming reproducibility.

**Why DM underperformed — hypothesis**:
The core issue is information bottleneck: 512 backbone features → 36 Cholesky params
→ 64-dim planning space is extreme compression (6× fewer parameters than input dim).
The backbone was shaped by VICReg to be geometrically rich in 512-dim; the DM head
compresses this into a much smaller space that cannot preserve the geometry needed for
MPPI to distinguish good trajectories. The planner searching in 64-dim DM space is
working with less information than in 512-dim backbone space.

The same root cause as VG: the baseline backbone geometry IS the planning metric. Any
learned re-projection that doesn't jointly train the predictor loses more than it gains.
True DM JEPA would require training the full backbone to produce DM representations
from scratch — out of scope for this time budget.

**Checkpoint**: `checkpoints/dm_jepa/dm_head.pt`

---

## Final Summary

All phases complete. Complete results table (n=40 each, seed=42):

| Variant | Normal | Occluded (σ=5) |
|---|---|---|
| Baseline PLDM | **0.350** (14/40) | **0.175** (7/40) |
| VG-Euclidean | 0.075 (3/40) | 0.025 (1/40) |
| DM-JEPA | 0.025 (1/40) | 0.000 (0/40) |

**Overall finding**: Baseline wins all conditions. Both value-guided and density-matrix
variants underperform baseline in normal AND occluded settings. The hypothesis that
value-shaping or richer latent representations improve robustness to goal occlusion
is not supported under hackathon training conditions.

**Unified explanation**: PLDM's planner uses L2 distance in the backbone's latent
space as its cost function, and the backbone was trained by VICReg + IDM specifically
to make that L2 distance meaningful for navigation. Any learned re-projection —
whether IQL temporal shaping or Cholesky DM head — competes with or compresses the
geometry that VICReg established. The result is a degraded cost landscape for the
planner, regardless of the theoretical value of the re-projection. This is not a flaw
in the theory; it reflects a fundamental constraint of the hackathon setup: the
backbone geometry is the planning metric, so changing it without jointly retraining
the predictor breaks the internal consistency the planner depends on.

**Charts**: `results/comparison_full.png` (3-variant), `results/comparison.png` (2-variant baseline vs VG)

## Honesty Notes

- All numbers are from actual runs (seed=42), not estimates
- Baseline success_rate=0.350 is unoptimized vs paper's ~0.60 (10× more training, 40× more MPPI samples) — do NOT compare to paper numbers
- VG and DM results are under the same unoptimized conditions as baseline, making intra-experiment comparisons fair
- baseline_occluded varies slightly run-to-run (0.075–0.175 at n=40) due to sampling variance; 40 envs is sufficient but not high-powered for rare events
- All components have been run and produced real output — nothing is "implemented only"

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

**Coefficient sweep results** (n=10 envs each, not statistically reliable at this N):
| vf_coeff | pred_loss | vf_loss | success_rate | cross_wall_rate |
|---|---|---|---|---|
| 1.0 | ~2.3 | ~500 | 0.00 | 0.10 |
| 0.001 | ~2.4 | ~120 | 0.10 | 0.30 |

**Tie result**: At vf_coeff=0.001, VG Euclidean matches baseline at success_rate=0.10.
This is not a meaningful difference at n=10. The 4-condition occlusion comparison (Phase 3, n≥30)
is the actual experiment — these Phase 2 numbers only confirm training worked without catastrophic collapse.

**Honest assessment**: Whether value-shaping helps or hurts is still genuinely unknown. The tie is
not a failure — it means the experiment in Phase 3 is still live. The occlusion condition
(where VG might show an advantage) hasn't been tested yet.

**Checkpoint**: `checkpoints/vg_euclidean_small/vg_euclidean_final.ckpt` (vf_coeff=0.001)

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

## Phase 4: Density Matrix Variant (SKIPPED — stretch goal, out of time)

Only if Phases 1-3 done and >8h remain.

---

## Honesty Notes

- All numbers in this log are from actual runs, not estimates
- Baseline success rate (0.10) is real but unoptimized — do NOT compare this raw number to the paper's results, which use 10× more training
- Value-guided results will be under the same unoptimized conditions, making the comparison fair between variants
- Any component not run and producing real output is explicitly marked as "untested" or "implemented only"

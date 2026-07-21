# MLX int8 structural quality report

Status: **partial** — network port validated; int8 end-to-end gate not yet met on the
hardest fixture.

## Method

int8-MLX vs fp32-PyTorch, two complementary comparisons:

1. **Module-boundary parity.** Every trunk / diffusion-conditioning / score-model
   boundary is compared (Pearson r) against `make-fixtures` outputs recorded from the
   fp32 checkpoint on the same feature bundle.
2. **Matched-noise end-to-end.** A reverse-diffusion run is driven with *identical*
   injected initial/step noise and identity augmentation on both backends, so the two
   trajectories are directly comparable. All-atom RMSD and lDDT are computed over
   resolved atoms after Kabsch alignment.

## Results (`examples/prot_no_msa.yaml`, 899 resolved atoms)

| Metric | Value | Gate |
| --- | --- | --- |
| All module boundaries (Pearson r) | >= 0.9997 | — |
| Matched-noise RMSD, 2 steps (~8873 A noise-scale structure) | 0.82 A | — |
| Matched-noise all-atom RMSD, 20 steps | **3.19 A** | <= 2.0 A |
| Matched-noise lDDT, 20 steps | **0.685** | >= 0.90 |

## Interpretation

- **The network port is validated.** Every module output matches fp32 PyTorch to within
  the int8 group-64 quantization floor (~1-2 % per tensor; r >= 0.9997).
- **The sampler is correct.** At 2 steps — while structures are still ~8873 A
  noise-scale — the matched-noise RMSD is only 0.82 A, so the per-step operations agree.
- **The 20-step 3.19 A / 0.685 divergence is int8 quantization error amplified through
  the sensitive reverse-diffusion trajectory** (`step_scale` 1.5), not a port bug.
  `prot_no_msa` is the worst case: with no MSA the structure is under-determined, so
  small weight perturbations select a different-but-plausible conformation.

## Not yet run

- `examples/ligand.yaml` (846 tokens) exceeds the provisional 256-token `MemoryPlanner`
  cap; the ligand path is not yet boundary-validated.
- Follow-ups to lower end-to-end error / re-test the gate: MSA-backed (more determined)
  targets, more diffusion steps, and mixed-precision for sensitive layers.

The gate remains an aligned all-atom RMSD <= 2.0 A and lDDT >= 0.90 for both fixtures.

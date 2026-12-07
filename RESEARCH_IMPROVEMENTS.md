# Research Improvements over the Meng et al. (TDSC 2026) Baseline

Companion to `RESEARCH_HANDOFF.md` (the gap audit). This file records what *this repo* changed, why, how it is
evaluated, and what is still unproven. **No benchmark numbers are claimed here**: the full-database run
(`bench_e2e.py --method all --n 40`) had not finished when this was written. Numbers belong in
`results/modern_upgrade_report.md` once that run completes.

Baseline files `cis.py`, `bench.py`, `test_cis.py`, `test_site.js` are unmodified by design.

## 1. Evaluation fixes (methodology)

| Gap in baseline | Change | Where |
|---|---|---|
| `bench.py` retrieves within a single CID level (e.g. 1-of-4 for CID6), inflating accuracy | Retrieve against the **full 500-image DB**, as `extract()` does | `bench_e2e.py` |
| Per-image accuracy hides catastrophic bit-slip (one wrong-level image shifts every later bit boundary) | Report **end-to-end message recovery**: BER, CER, exact-message recovery rate (EMRR) | `bench_e2e.py` |
| Shared global attack RNG, worker-order dependent | Deterministic per-(attack, image, trial) seeding via `derive_seed`; optional `rng` arg on every attack | `attacks.py` |
| Long runs lose everything on crash/OOM | Per-attack JSON checkpoints (`cache/ckpt_*`), lazy per-image decode | `bench_e2e.py` |

## 2. Tier 1: classical pipeline, repaired

- **Aspect-preserving prep** instead of squashing to 512x512, which breaks SIFT's isotropic-scale assumption on cropped inputs.
- **RootSIFT** descriptors (L1-normalise, sqrt) for a better Hellinger-kernel match metric.
- **Debiased FLANN shortlist** (K=15, 1-NN votes divided by sqrt(keypoint count)) to counter hubness from keypoint-dense images; an exact-bound skip stops verification once the remaining candidates cannot win.
- **USAC_MAGSAC** homography instead of plain RANSAC at a fixed 5 px threshold.
- **`RSErasureCodec`** (`modern/codecs.py`): Reed-Solomon over 4-bit symbols with whitening and CRC32. Unreliable images are treated as erasures ranked by match confidence (capped at `nsym`), turning silent mis-identifications into correctable erasures. Rationale: erasures cost half the parity of errors.

## 3. Tier 2: neural cascade

`NeuralCascadeRetriever` (`modern/retrievers.py`):

1. **Stage 1:** DINOv3-Small global embedding (DINOv2 fallback) + FAISS cosine search.
2. **Margin gate:** if `top1 - top2 >= tau_stage1` (0.08), accept; otherwise escalate. The margin `delta_s` and `s1_pred_id` are recorded per query so the gate can be calibrated and its false-accept rate measured.
3. **Stage 2:** XFeat keypoints + LightGlue matching + MAGSAC verification, on the shortlist only.
4. Same `RSErasureCodec` back end. Low-variance-image guard and keypoint clamping avoid undefined behaviour on degenerate inputs.

Targets the attacks that defeat classical SIFT: Sketch, Crayon, Full color, large rotations, border overlays, social-media recompression.

## 4. Verification

- `python test_cis.py`: baseline self-checks pass.
- `pytest test_modern.py`: 8 tests pass (attack determinism single/multi-process, codec round-trip and erasure/error/CRC limits, Tier-1 and Tier-2 edge cases, Tier-1 and Tier-2 e2e round-trips).
- Full-run gate: tier1 must beat baseline on per-image accuracy **and** EMRR; tier2 must report Stage-2 trigger rate and `delta_s` false-accept rate.

## 5. Known limitations (honest)

- **Results pending.** Tier1/Tier2 superiority is a hypothesis until the n=40 full run is complete.
- **Attacks are OpenCV simulations** of Meitu/WeChat/Weibo, not real platform pipelines.
- **Threat model unchanged:** key space is still a K-means integer seed; selection-distribution steganalysis and filename-based ordering (no framing) are not addressed.
- `tau_stage1=0.08` is untuned; if the Stage-2 trigger rate exceeds ~50% the cascade loses its speed advantage.
- Tier2 needs a GPU for practical throughput; CPU is ~73 ms/img for DINOv3-S batch embedding plus a slow first LightGlue call.

## 6. Next steps

1. Finish the full run; fill the report (overall, per-category, payload, top-10 hardest attacks, `delta_s` calibration).
2. Calibrate `tau_stage1` on a held-out split rather than by hand.
3. Ablate each Tier-1 component (prep, RootSIFT, debiased shortlist, MAGSAC, codec) to attribute gains.
4. Replace greedy CID assignment with Hungarian assignment; study key entropy.
5. Add sequence framing (index + length header) so order survives platforms that strip filenames.
6. Evaluate on real social-platform round-trips.

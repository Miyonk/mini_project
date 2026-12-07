# Research Handoff: Advancing Robust Coverless Image Steganography

**Repository:** `mini_project/`
**Baseline:** Reproduction of Meng et al., *"Toward Resisting Black-Box Attacks: A Robust Coverless Image Steganography Based on Hierarchical CID and Dual SIFT"*, IEEE TDSC 23(1), 2026.
**Purpose of this document:** Provide a technical audit of the current codebase, identify scientific and engineering gaps in both the implementation and the underlying Meng et al. (2026) design, and define a prioritized, publication-grade research roadmap.

---

## 1. Current State & Codebase Inventory

The repository is a compact, self-contained baseline (~700 LOC across Python and JS/HTML) with minimal dependencies (`opencv-python`, `numpy`, `scikit-learn`, `gradio` in `requirements.txt`). Note that `data/`, `cache/`, `results/`, `stego/`, and generated `site/*.jpg` / `site/data.json` are gitignored and **not currently present** on disk.

| File | Role | Key Implementation Details |
|---|---|---|
| `cis.py` | Core steganography & retrieval engine | Resizes images to square `512×512` (`prep`); extracts OpenCV SIFT (`sift`); builds hierarchical `levels` via `KMeans(..., init="k-means++", n_init=1, random_state=key)` on min-max normalized mean descriptors `F` + greedy sequential centroid assignment (`build_cid`); sorts each level by `raw.max(1)` (`delta`); hides/unhides UTF-8 bitstreams greedily across levels (`hide`/`unhide`); retrieves via `FlannBasedMatcher` vote shortlist (`SHORTLIST=3`) + `BFMatcher` Lowe ratio (`T=0.7`) + `cv2.findHomography(..., RANSAC, 5.0)` (`MIN_MATCH=10`). |
| `attacks.py` | 60-attack evaluation suite | `WHITE` (21: 11 `GEOMETRIC` + 10 non-geometric), `BLACK` (12 OpenCV-simulated Meitu/filter/watermark/border effects), `MIXED` (13 combined white-box), `HYBRID` (12 white + black-box), `SOCIAL` (2 OpenCV-simulated WeChat/Weibo downscale+JPEG). Uses a module-global `_rng = np.random.default_rng(0)`. |
| `bench.py` | Paper reproduction & ablation runner | Evaluates intra-level retrieval accuracy (`ours.retriever(lv)`), `single-sift` (top-K by file size), `no-retrieval` (`nearest_mean`, eq. 22), closed-form capacity/repetition/utilization metrics, and CID build timings. Outputs `results/robustness.csv` and `results/report.md`. |
| `fetch_voc.py` | Dataset bootstrapper | Streams the PASCAL VOC2012 tar and saves the first `N=500` JPEGs to `data/voc500`. |
| `app.py` | Interactive local web demo | Gradio UI (`Hide` / `Extract`) that numbers exported files `000`, `001`… to preserve transmission order without modifying image bytes. |
| `export_site.py`, `site/index.html`, `site/hide.js` | Static web explainer | Exports contact-sheet sprites (`sprite.jpg`, `attacks.jpg`) and `data.json` for one sample message (`"meet at dawn"`), plus a JS port of `hide()`. |
| `test_cis.py`, `test_site.js` | Verification scripts | Unit checks for `level_sizes`, closed-form formulas, `hide`/`unhide` round-trips, one end-to-end VOC500 round-trip (`jpeg(90)` + `rotate(10)`), and Python/JS `hide()` parity. |

---

## 2. Critical Scientific & Technical Gaps

Before designing new methods, any researcher picking up this codebase should recognize the structural flaws in the current setup and in the Meng et al. (2026) formulation itself:

### A. Evaluation & Methodology Discrepancies
1. **Intra-Level Benchmarking vs. Full-Database Extraction:**
   - In `cis.py`, `CIS.extract()` builds a `Retriever` across **all** CID levels combined (`np.concatenate(self.levels)`).
   - In `bench.py` (`_init` and `main`), however, `ours.retriever(lv)` constructs a separate `Retriever` **restricted to a single level `lv`**. For `voc500` (`level_sizes(500) = [256, 128, 64, 32, 16, 4]`), `CID6` is evaluated as a 1-out-of-4 classification problem rather than 1-out-of-500! This artificially inflates per-level robustness (`Table XVIII`) and hides cross-level false matches that break real `extract()` calls.
2. **Per-Image Accuracy Masks Catastrophic Bit-Slip in `hide()`/`unhide()`:**
   - Each level `u` encodes `L[u]` bits (`[8, 7, 6, 5, 4, 2]` for `M=500`). If a single image from level `u` is misidentified as an image from level `u'` (`L[u'] != L[u]`), `unhide()` shifts bit boundaries for the **entire remainder of the message**.
   - Worse, the final image encodes `pad`; if it is misidentified, the message length truncation breaks. There is currently no end-to-end message recovery evaluation (Bit Error Rate, Character/Word Error Rate, Exact Message Recovery Rate) in `bench.py`.
3. **Non-Deterministic / Worker-Corrupted Attack RNG:**
   - `attacks.py` shares a single `_rng = np.random.default_rng(0)`. Under `bench.py`'s `ProcessPoolExecutor`, each worker forks/spawns with identical `_rng` state or non-deterministic task interleaving, making noisy attacks (`gauss_noise`, `salt_pepper`, `speckle`) depend on worker scheduling rather than `(image_id, attack_name, trial)`.
4. **Small, Visually Heterogeneous Dataset Bias:**
   - `voc500` contains 500 diverse PASCAL VOC images. In real deployments (e.g., personal photo albums, burst photography, fine-grained domains like `Clothing & Models`, or AI-generated image pools), high inter-image visual similarity causes severe SIFT keypoint collisions and mean-descriptor collapse.
5. **Simulated Black-Box & Social Attacks:**
   - `BLACK` and `SOCIAL` in `attacks.py` are hand-crafted OpenCV approximations (`_dodge`, `bilateralFilter`, `putText`, `social(1080, 75)`). They do not capture non-linear ISP/app pipelines, Chroma subsampling (`4:2:0`), progressive/HEIF/WebP re-encoding, or screenshot/camera recapture distortion.

### B. Algorithmic & Retrieval Weaknesses
1. **Aspect-Ratio Distortion in `prep(img, size)`:**
   - `cis.py` uses `cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)`, squashing rectangular images to `512×512`. If an attacker crops an image (changing its aspect ratio) and the receiver resizes the cropped image to `512×512`, horizontal and vertical scales distort asymmetrically—violating SIFT's isotropic scale invariance and hurting RANSAC homography estimation.
2. **FLANN Shortlist Hubness & High-Keypoint Bias (`SHORTLIST = 3`):**
   - `Retriever.query_feats` uses raw `np.bincount` over 1-NN FLANN matches (`trees=4, checks=32`) to pick only `SHORTLIST = 3` candidates. Images with unusually dense SIFT keypoints (e.g., foliage, textures, tiled watermarks) disproportionately attract 1-NN votes ("hubness"), crowding out the true image from the top-3 shortlist—especially under style/noise attacks. Furthermore, FLANN is approximate and fails silently (`best = (int(cands[0]), 0, None)`) when `len(good) < MIN_MATCH` (`10`), giving downstream decoding **zero confidence or erasure signal**.
3. **Suboptimal Greedy CID Assignment (`build_cid`):**
   - `build_cid` picks one image per K-means centroid greedily (`for k in range(K): argmin(D[:, k])` with `np.inf` masking). The assignment depends on arbitrary centroid ordering from `k-means++` rather than minimizing total quantization distortion (Hungarian / linear sum assignment).
   - Also note a subtle paper discrepancy already caught in `cis.py` (line 194): paper eq. 14 specifies `delta = max(d~)`, which equals `1.0` for every vector after eq. 6 min-max normalization; `cis.py` falls back to `raw.max(1)`. Whether `raw.max(1)` is a stable or discriminative sorting key under key/domain shifts has not been studied.
4. **SIFT Vulnerability to Photometric/Gradient Inversion & Non-Planar Warps:**
   - `sketch`, `crayon`, `full_color`, and heavy blur/beautification alter local gradient polarity and texture contrast, collapsing classical SIFT Lowe-ratio matches.
   - `cv2.findHomography` assumes a planar projective transform; heavy lens distortion, localized elastic warps, or `folded_border` / `stamp_border` violate a global 8-DOF homography unless cropped borders are rejected by RANSAC.

### C. Security, Steganalysis & Channel Assumptions
1. **Weak Key Space & Kerckhoffs Vulnerability:**
   - The shared secret `key` is only an integer seed for `KMeans(..., random_state=key)`. Because `n_init=1` K-means++ on 128-D normalized mean descriptors is low-entropy and integer-seeded, an adversary with the public image pool can brute-force small integer keys or perform structural attacks against cluster stability.
2. **Steganalytic Detectability (Coverless ≠ Undetectable):**
   - Even though no pixels are modified, `hide()` always consumes `CID1` first and only spills to `CID2+` on bit collisions, creating a **non-uniform level/image selection distribution**.
   - Sequential random PASCAL photos have near-zero semantic coherence (easily flagged by CLIP/VLM sequence perplexity or topic-shift detectors).
3. **Order Dependence & Missing Framing:**
   - Both `cis.py` CLI and `app.py` rely on sorted filenames (`000.jpg`, `001.jpg`, …) to preserve image order. Messaging platforms strip filenames and often reorder multi-image batches or drop corrupt attachments.

---

## 3. Research Roadmap (Prioritized Workstreams)

### Workstream 1: Methodological Rigor & Comprehensive Benchmarking (Foundational)
*Goal: Establish a leak-free, reproducible, statistically sound evaluation suite before proposing new algorithms.*

1. **Full-Index End-to-End Message Recovery Benchmark (`bench_e2e.py`):**
   - Evaluate `CIS.extract()` against the **entire** dataset retriever (`np.concatenate(self.levels)`), not just `retriever(lv)`.
   - Report both **Per-Image Retrieval Accuracy** and **End-to-End Message Metrics**: Bit Error Rate (BER), Normalized Edit Distance / Character Error Rate (CER), Exact Message Recovery Rate (EMRR), and Confusion Matrix across CID levels (`u -> u'`).
   - Test diverse payloads: short (`16B`), medium (`64B`), high-collision/repeated-byte strings (`"aaaa..."`), and capacity-saturated payloads (`repeats > 0`).
2. **Multi-Seed & Deterministic Attack Hygiene:**
   - Replace global `_rng` in `attacks.py` with deterministic per-`(image_id, attack_name, trial)` generators (`np.random.default_rng(seed)`).
   - Run benchmarks across `K >= 5` independent `key` seeds and report `mean ± std`.
3. **Aspect-Ratio-Preserving Preprocessing Ablation:**
   - Compare current `prep(img, size)` (`size × size` warping) against longest-side scaling (`max(h, w) -> size`, preserving aspect ratio) and multi-scale/unwarped matching. Measure impact specifically on `edge_crop`, `center_crop`, `stamp_border`, and `SOCIAL`.
4. **Scale & Domain Stress Testing:**
   - Extend `fetch_voc.py` / data loaders to support:
     - Full PASCAL VOC2012 (`M = 11,540`) and MS COCO 2014 (`M = 82,783`) for scaling laws (retrieval accuracy, FLANN memory, build/query latency vs. `M`).
     - **Visually Homogeneous / Fine-Grained Pools** (e.g., Stanford Cars, Oxford Pets, DeepFashion/Clothing, or synthetic Stable Diffusion / Flux images from narrow prompts) to stress-test descriptor collisions where Meng et al.'s assumptions are weakest.

---

### Workstream 2: Erasure-Aware Channel Coding & Synchronization-Safe Framing
*Goal: Eliminate bit-slip failures and turn partial image retrieval failures into 100% message recovery.*

1. **Fixed-Width Framing vs. Variable-Width Bit-Slip:**
   - Analyze why variable-bit `L[u]` packing fails on a single level misclassification (`u -> u'`).
   - Explore two cleaner coding designs:
     - **Explicit Block Header + Fixed-Size ECC Blocks**, or
     - **Explicit Per-Image Level/Position Awareness:** Use error-correcting codes over GF($2^m$) (e.g., **Reed-Solomon**) or rateless **Fountain / LT / Raptor codes** paired with variable-rate symbol packing, plus a CRC-16/32 integrity check.
2. **Confidence-Guided Erasure Decoding (`J`-Margin):**
   - `Retriever.query_feats` currently returns a hard guess even when `J == 0` (`best[1] == 0`), forcing an unflagged substitution error into `unhide()`.
   - Calibrate an **erasure detector** using `(J_top1, J_top1 - J_top2, len(good))`: when `J_top1 < tau` (e.g., `tau = MIN_MATCH`), emit an **ERASURE** symbol (`?`) instead of a random image ID. Because Reed-Solomon / Fountain codes correct **twice as many erasures as unknown errors** ($2e + t \le d_{\min}-1$), erasure-aware decoding should dramatically improve EMRR under `Rotation 50°`, `Crayon`, `Rotation 30° + C-H-E`, and `stamp_border` hybrids.
3. **Order-Invariant / Permuted Channel Support:**
   - Investigate **Set-Based / Order-Independent Coverless Coding** (e.g., encoding `(seq_idx, payload_chunk)` or sorting retrieved images by a canonical key derived from the shared secret `key` rather than relying on `000, 001` filenames). Compare capacity overhead vs. robustness to platform batch reordering.

---

### Workstream 3: Modern Feature Representations & Calibrated Two-Stage Retrieval
*Goal: Replace fragile SIFT/FLANN heuristics with stronger local/global descriptors and analyze the accuracy–latency–compute Pareto frontier.*

1. **Classical Drop-In Upgrades (Zero Deep Learning Overhead):**
   - **RootSIFT** (L1-normalize SIFT descriptors + element-wise `sqrt`, Hellinger kernel): trivial drop-in in `sift()` with well-known gains on retrieval benchmarks.
   - **Normalized FLANN Voting / TF-IDF / Inverse Keypoint Weighting:** Replace raw `votes = np.bincount(...)` with `votes[c] / (len(desc[c]) ** alpha)` or mutual-NN filtering before shortlisting, and ablate `SHORTLIST ∈ {3, 10, 25, 50, all}` to quantify how much accuracy `SHORTLIST = 3` currently leaves on the table.
   - **Optimal CID Assignment:** Replace greedy `build_cid` loop with `scipy.optimize.linear_sum_assignment` (Hungarian matching) and test whether K-means centroid selection actually outperforms farthest-point sampling (k-center greedy) or mutual-information/graph-dispersion selection on retrieval separability.
2. **Learned Local & Global Visual Features:**
   - **Stage 1 (Fast Coarse Prefilter):** Replace raw FLANN descriptor bags with compact global embeddings (**DINOv2**, **CLIP**, **SigLIP**, or **ConvNeXt/GeM** pooling) indexed via **FAISS** (`IndexFlatIP` / `HNSW`). Evaluate at `M = 10k–100k` where SIFT FLANN memory explodes (`O(M * #kps * 128B)`).
   - **Stage 2 (Geometric Verification):** Compare `SIFT + RANSAC Homography` against **SuperPoint + LightGlue**, **ALIKED + LightGlue**, **DISK + LightGlue**, and **LoFTR**—especially on the failure cases of Meng et al. (`Sketch`, `Crayon`, `Full color`, `Rotation 50°`, `Folded border`, heavy blur/JPEG).
   - **Geometric Model Selection:** Compare `findHomography` vs. `estimateAffinePartial2D` / `findFundamentalMat` and study adaptive `ransacReprojThreshold` + MAGSAC++ (`cv2.USAC_MAGSAC`) vs. classical RANSAC.

---

### Workstream 4: Cryptographic Keying & Covertness / Steganalysis
*Goal: Move beyond "no pixel modification = secure" and formalize & harden against behavioral/semantic steganalysis.*

1. **Cryptographically Sound CID Construction:**
   - Replace single-integer `KMeans(..., random_state=key)` with a proper **keyed PRF / cryptographic permutation + keyed feature projection** (e.g., HKDF-derived seed for orthogonal/Johnson-Lindenstrauss projection of `F` + keyed Fisher-Yates / Feistel permutation of `(level, index)` slots). Ensure Kerckhoffs's principle holds even when the attacker knows the exact public dataset.
2. **Behavioral & Semantic Steganalysis Suite:**
   - Implement a **Warden / Steganalyzer** benchmark evaluating:
     - **Level-Distribution Chi-Square / KL Divergence:** Detect `hide()`'s heavy bias toward `CID1` vs. uniform random image sampling from the pool.
     - **Semantic Coherence Score:** Use CLIP cosine similarity or VLM caption coherence across consecutive stego images vs. natural user photo sequences (e.g., real album bursts or topic-coherent MS COCO captions).
3. **Distribution-Preserving & Semantic-Coherent Cover Selection:**
   - **Rejection / Randomized Level Sampling:** Modify `hide()` so image selection across levels matches a target natural prior (or uses randomized padding/hashing over multiple candidate images per codeword, trading small capacity for statistical indistinguishability).
   - **Semantic-Constrained Stego Selection:** Partition/index images within semantic clusters (e.g., "dogs", "street scenes", "indoors") so an entire stego sequence comes from a single plausible context/album—then benchmark the resulting trade-off between **semantic covertness** and **inter-image SIFT confusion**.

---

### Workstream 5: Realistic Threat Models & Adaptive Adversarial Attacks
*Goal: Stress-test against real-world channels and an adversary who knows the retrieval mechanism.*

1. **Realistic Channel & Generative Attacks:**
   - **Real Codec/Transform Pipeline:** Add WebP/AVIF, JPEG chroma subsampling + progressive re-saves, random aspect-ratio crops (not just centered black-mask `center_crop`/`edge_crop`), perspective camera-recapture simulation (moire + gamma + barrel distortion + glare), and real **neural compression** (e.g., CompressAI / BMS / Cheng2020) or **generative restoration/editing** (diffusion denoising / SDEdit / super-resolution).
2. **Adaptive White-Box / Gray-Box Attacks Against Feature Retrieval:**
   - Craft bounded $L_\infty$ / $L_2$ adversarial perturbations ($\epsilon \le 4/255$ or $8/255$) targeting SIFT keypoint suppression, descriptor drift, or **targeted feature collision** (forcing image $A$ to match image $B$ in `Retriever`), and evaluate whether learned matchers (LightGlue/DINOv2) or randomized/ensemble feature verification resist adaptive attacks better than SIFT.

---

### Workstream 6: Research Engineering & Reproducibility Infrastructure
*Goal: Make the codebase modular enough to run multi-method, multi-dataset sweeps cleanly.*

1. **Plug-in Abstractions:**
   - Refactor `cis.py` into clean interfaces:
     - `FeatureExtractor` (`SIFT`, `RootSIFT`, `SuperPoint`, `ALIKED`, `DINOv2`)
     - `Indexer / CIDBuilder` (`HierarchicalKMeans`, `OptimalBipartiteCID`, `SemanticCID`, `FileSizeBaseline`)
     - `Retriever` (`FLANN+RANSAC`, `FAISS+LightGlue`, `MAGSAC++`, `NearestMean`)
     - `Codec` (`RawGreedy`, `RS_Erasure`, `Fountain`, `OrderInvariant`)
2. **Telemetry & Feature Cache Versioning:**
   - Include `(extractor_name, extractor_params, resize_mode, size)` in the `cache/*.npz` key (and handle 0-keypoint edge cases safely—currently `np.concatenate(pts)` / `np.concatenate(desc)` assumes non-empty lists and at least one keypoint).
   - Log per-query diagnostics to Parquet/JSONL: `true_id`, `pred_id`, `true_level`, `pred_level`, `flann_rank_of_true`, `num_lowe_good`, `J_top1`, `J_top2`, `margin`, `query_ms`.
3. **Configuration & Automated Tests:**
   - Move CLI args & sweep grids to YAML/dataclass experiment configs; add `pytest` unit/regression tests covering `attacks.py` determinism, erasure codec recovery under synthetic erasures, cache invalidation, and `Retriever` edge cases (`< 2` keypoints, `0` matches).

---

## 4. Candidate Publishable Research Angles

If the target outcome is a workshop/conference/journal paper extending or critiquing Meng et al. (IEEE TDSC 2026), these are the strongest angles emerging directly from this codebase:

1. **Position / Critique + Fix Paper ("Synchronization, Shortlist Bias, and Covertness in Feature-Based Coverless Steganography"):**
   - Document the empirical gap between intra-level single-image evaluation (`bench.py` / Meng et al. Table XVIII) and full-database end-to-end message recovery (`CIS.extract`), quantify bit-slip failure, and show that **erasure-aware channel coding + aspect-preserving RootSIFT/MAGSAC++ + cryptographic level-balancing** closes the gap with zero extra pixel distortion.
2. **Hybrid Foundation-Model Retrieval for Severe Black-Box & Semantic Attacks:**
   - Show where SIFT breaks (`Sketch`, `Crayon`, `Rotation 50°`, `Scaling`, neural editing, visually homogeneous datasets) and propose a **DINOv2/CLIP global prefilter + LightGlue geometric verifier** inside a hierarchical CID, achieving higher robustness at lower memory and query latency for $M \ge 10^4$ images.
3. **Context-Coherent & Steganalysis-Resistant Coverless Steganography:**
   - Formalize **behavioral & semantic steganalysis** for coverless photo selection, demonstrate that naive hierarchical CID is detectable via level-frequency skew and CLIP sequence incoherence, and propose a **semantic-cluster-conditioned, distribution-preserving CID** that maintains high payload capacity even within visually similar single-topic albums.

---

## 5. Day-1 Onboarding Checklist (Before Writing New Research Code)

Run these steps to materialize the baseline environment and verify current reproduction numbers first:

1. **Create environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```
2. **Download baseline dataset (`voc500`) and run self-checks:**
   ```powershell
   python fetch_voc.py --n 500 --out data/voc500
   python test_cis.py
   ```
3. **Run fast baseline benchmark & inspect `results/report.md`:**
   ```powershell
   python bench.py --images data/voc500 --n 40
   ```
   *(Remove `--n 40` for the full 256-image CID1 + deeper-level sweep once verified.)*
4. **First diagnostic experiment to run before changing any algorithm:**
   - Write a small script comparing `ours.retriever(lv)` (current `bench.py`) vs. `ours.retriever()` (full-pool `CIS.extract`) on **end-to-end message recovery** (`EMRR` / `BER`) across the 60 `ATTACKS`. This establishes the true ground-zero baseline that every subsequent improvement should beat.

"""Re-run the paper's experiments on a local image folder.

Protocol (Sec. IV): l = 8, so every image of CID1 (256 of the 500 images) is a stego image. It is attacked, then
retrieved inside CID1; Acc (eq 21) = share retrieved correctly. Table XVIII repeats this for each deeper level.
Writes results/robustness.csv and results/report.md.

  python bench.py --images data/voc500 [--n 40] [--T 0.7] [--size 512]
"""
import argparse, csv, math, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from attacks import ATTACKS, BLACK, GEOMETRIC, HYBRID, MIXED, SOCIAL, WHITE

# Reference numbers from the paper ("Ours" column). Black-box and ablation: the paper reports no PASCAL numbers,
# so Clothing & Models (Tables XII, XIX) is used and labelled as such.
PAPER = {
    **{k: 100.0 for k in [*WHITE, *BLACK, *MIXED, *HYBRID, *SOCIAL]},
    "Rotation 30°": 99.2, "Rotation 50°": 97.7, "C-H-E": 99.2,                     # Table X
    "Crayon": 96.1,                                                                  # Table XII
    "S&P + Rotation 30°": 98.8, "Rotation 30° + C-H-E": 94.9,                        # Table XV
    "Edge cropping 5% + sketch": 99.2, "Edge cropping 5% + stamp border": 99.6,     # Table XVI
    "Rotation 30° + sketch": 94.9, "Rotation 30° + tiled watermark": 98.4, "Rotation 30° + stamp border": 91.8,
    "S&P 0.001 + sketch": 99.6, "S&P 0.001 + stamp border": 99.6, "Median 3×3 + sketch": 99.6,
}
PAPER_AVG = {"geo": 99.7, "nongeo": 99.9, "white": 99.8, "black": 99.7}
PAPER_ABLATION = {"ours": 99.6, "single-sift": 93.8, "no-retrieval": 71.8}          # Table XIX, Clothing & Models
PAPER_LEVELS = [99.81, 99.96, 99.72, 100.0, 100.0, 100.0]                           # Table XVIII, PASCAL
PAPER_TIMES = [0.3824, 0.4025, 0.4318, 0.4421, 0.4508, 0.4648]                      # Table XXI


def p_repeat(l, n):  # eq 3: chance that n segments of l bits contain a repeat
    return 1.0 if n > 2 ** l else 1 - math.prod((2 ** l - k) / 2 ** l for k in range(n))


def capacity(L, lmax):  # eq 20: images needed for L secret bits
    return math.ceil(L / lmax) + 1


def utilization(M):  # Fig. 6: share of the dataset that ends up in some CID level
    from cis import level_sizes
    return sum(level_sizes(M)) / M


_W = {}


def _init(images, size, key, T):
    import cv2
    from cis import CIS
    cv2.setNumThreads(1)  # one process per core already
    ours, single = CIS(images, size, key, T), CIS(images, size, key, T, method="filesize")
    _W.update({"paths": ours.paths, "size": size, "ours": [ours.retriever(lv) for lv in ours.levels],
              "single-sift": [single.retriever(single.levels[0])]})


def _run(job):
    from cis import imread, prep, sift
    method, u, g, names = job
    img, r, out = imread(_W["paths"][g]), _W[method][u], []
    for name in names:
        qp, qd = sift(prep(ATTACKS[name](img), _W["size"]))
        got, J, _ = r.query_feats(qp, qd)
        out.append((f"ours-L{u + 1}" if method == "ours" and u else method, name, g, int(got == g), J))
        if method == "ours" and u == 0:
            out.append(("no-retrieval", name, g, int(r.nearest_mean(qd) == g), 0))
    return out


def main():
    from cis import CIS
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/voc500")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--T", type=float, default=0.7)
    ap.add_argument("--key", type=int, default=0)
    ap.add_argument("--n", type=int, default=0, help="test images per level (0 = all, as in the paper)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    t0 = time.time()
    ours, single = CIS(a.images, a.size, a.key, a.T), CIS(a.images, a.size, a.key, a.T, method="filesize")
    pick = lambda ids: ids if not a.n else ids[np.linspace(0, len(ids) - 1, min(a.n, len(ids))).astype(int)]
    ablation = [*WHITE, *BLACK]
    jobs = ([("ours", 0, int(g), list(ATTACKS)) for g in pick(ours.levels[0])]
            + [("single-sift", 0, int(g), ablation) for g in pick(single.levels[0])]
            + [("ours", u, int(g), list(WHITE)) for u in range(1, len(ours.levels)) for g in pick(ours.levels[u])])
    print(f"{len(jobs)} images x attacks on {a.workers} workers ...")
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.images, a.size, a.key, a.T)) as ex:
        for i, out in enumerate(ex.map(_run, jobs, chunksize=2), 1):
            rows += out
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "robustness.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("method", "attack", "image", "correct", "J"), *rows])
    acc = {}
    for m, name, _, ok, _ in rows:
        acc.setdefault((m, name), []).append(ok)
    acc = {k: 100 * np.mean(v) for k, v in acc.items()}
    write_report(a, ours, acc, len(pick(ours.levels[0])), time.time() - t0)


def write_report(a, ours, acc, n_test, secs):
    pct = lambda x: f"{x:.1f}%"
    avg = lambda m, names: np.mean([acc[m, k] for k in names])
    L = []

    def table(title, names, ref, extra=()):
        L.extend([f"\n### {title}\n", "| Attack | This reproduction | Paper |", "|---|---:|---:|"])
        L.extend(f"| {k} | {pct(acc['ours', k])} | {pct(PAPER[k])} |" for k in names)
        L.extend(f"| **{lbl}** | **{pct(avg('ours', ks))}** | **{pct(p)}** |" for lbl, ks, p in extra)
        L.append(f"\n<sub>Paper column: {ref}</sub>")

    M = len(ours.paths)
    L += ["# Reproduction report: Hierarchical CID + Dual SIFT coverless steganography",
          f"\nDataset `{a.images}` (M = {M}), W×H = {a.size}², T = {a.T}, key = {a.key}. "
          f"CID levels {[len(lv) for lv in ours.levels]} (bits/image {ours.L}). "
          f"{n_test} CID1 stego images per attack, retrieved inside CID1 (l = 8). Run time {secs / 60:.1f} min.",
          "\n## Closed-form results (Sec. II-D, Table IV, Fig. 6)\n",
          f"- Repetition probability with one CID, l = 8, n = 100 (eq 3): **{100 * p_repeat(8, 100):.9f}%** "
          "(paper: 99.999999983%)",
          "\n| Dataset | M | l_max | Images for 1B / 10B / 100B / 1KB (eq 20) | Utilization, ours | DCMH-CNN (one CID) |",
          "|---|---:|---:|---|---:|---:|"]
    for name, m in [("PASCAL VOC2012", 11540), ("MS COCO2014", 82783), ("this run", M)]:
        lm = int(math.log2(m))
        L.append(f"| {name} | {m} | {lm} | {' / '.join(str(capacity(8 * b, lm)) for b in (1, 10, 100, 1024))} "
                 f"| {pct(100 * utilization(m))} | {pct(100 * 2 ** lm / m)} |")
    L.append("\n<sub>Paper: l_max 13 / 16, images 2/8/63/632 and 2/6/51/513, utilization ≈100% vs 71.0% / 79.2%.</sub>")

    L.append("\n## Robustness")
    table("White-box attacks (Table X, PASCAL VOC2012)", WHITE, "Table X, PASCAL VOC2012",
          [("Geometric average", GEOMETRIC, PAPER_AVG["geo"]),
           ("Non-geometric average", [k for k in WHITE if k not in GEOMETRIC], PAPER_AVG["nongeo"]),
           ("Average", WHITE, PAPER_AVG["white"])])
    table("Black-box attacks, simulated (Table VI / XII)", BLACK,
          "Table XII, Clothing & Models (no PASCAL black-box numbers in the paper); the paper used the Meitu "
          "Xiuxiu app, here each effect is an OpenCV approximation", [("Average", BLACK, PAPER_AVG["black"])])
    table("Stronger and mixed white-box attacks (Table XV)", MIXED, "Table XV, PASCAL VOC2012")
    table("White-box + black-box hybrids (Table XVI)", HYBRID, "Table XVI, PASCAL VOC2012")
    table("Social-media recompression, simulated (Table XVII)", SOCIAL, "Table XVII, real WeChat / Weibo uploads")

    abl = [*WHITE, *BLACK]
    L += ["\n## Ablation (Table XIX), average over the white-box + black-box attacks\n",
          "| Method | This reproduction | Paper (Clothing & Models) |", "|---|---:|---:|",
          *(f"| {lbl} | {pct(avg(m, abl))} | {pct(PAPER_ABLATION[m])} |" for lbl, m in
            [("Ours (dual SIFT)", "ours"), ("Single-SIFT (CID = top-K by file size)", "single-sift"),
             ("No-retrieval (eq 22, nearest mean descriptor)", "no-retrieval")]),
          "\n## Each CID level (Table XVIII), average over white-box attacks\n",
          "| Level | Images | This reproduction | Paper (PASCAL) |", "|---|---:|---:|---:|"]
    for u, lv in enumerate(ours.levels):
        m = "ours" if u == 0 else f"ours-L{u + 1}"
        L.append(f"| CID{u + 1} | {len(lv)} | {pct(avg(m, WHITE))} | "
                 f"{f'{PAPER_LEVELS[u]:.2f}%' if u < len(PAPER_LEVELS) else '-'} |")
    L += ["\n## CID construction time (Table XXI), cumulative\n",
          "| Levels built | This machine | Paper |", "|---|---:|---:|",
          *(f"| {u + 1} | {t:.3f}s | {f'{PAPER_TIMES[u]:.3f}s' if u < len(PAPER_TIMES) else '-'} |"
            for u, t in enumerate(ours.build_times))]
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {a.out}/report.md")


if __name__ == "__main__":
    main()

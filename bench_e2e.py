"""Full-database End-to-End Benchmark for Coverless Image Steganography.

Evaluates retrieval against the ENTIRE gallery (1-out-of-M, not intra-level) and
end-to-end message recovery (BER, CER, EMRR, latency) across all 60 attacks in attacks.py.

Usage:
  python bench_e2e.py --method baseline --n 40
  python bench_e2e.py --method tier1 --n 40
  python bench_e2e.py --method tier2 --n 40
  python bench_e2e.py --method all --n 40 --report results/modern_upgrade_report.md
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import sys
import time
from typing import Any

import cv2
import numpy as np

from attacks import ATTACKS, BLACK, GEOMETRIC, HYBRID, MIXED, SOCIAL, WHITE, apply_attack
from cis import CIS, bits_to_text, build_cid, features, hide, imread, level_sizes, list_images, mean_desc, prep, text_to_bits, unhide

# Fixed suite of test payloads: 16B ASCII, 64B UTF-8, and high-collision repeated string
PAYLOADS: dict[str, str] = {
    "16B_ASCII": "Meet at dawn 042",
    "64B_UTF8": "Meet at north gate 06:00 — café rendezvous! αβγδ 2026-07!",
    "REPEAT_12B": "aaaaaaaaaaaa",
}

CATEGORIES: dict[str, list[str]] = {
    "WHITE": list(WHITE),
    "GEOMETRIC": list(GEOMETRIC),
    "NON_GEOMETRIC": [k for k in WHITE if k not in GEOMETRIC],
    "BLACK": list(BLACK),
    "MIXED": list(MIXED),
    "HYBRID": list(HYBRID),
    "SOCIAL": list(SOCIAL),
}


def load_cis_fast(image_dir: str, size: int = 512, key: int = 0, T: float = 0.7) -> CIS:
    """Construct a CIS object identically to cis.CIS, reading the .npz cache in a single pass."""
    cache_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "cache",
        f"{os.path.basename(os.path.normpath(image_dir))}_{size}.npz",
    )
    paths = list_images(image_dir)
    if len(paths) < 8:
        raise ValueError(f"need at least 8 images in {image_dir}")
    names = np.array([os.path.basename(p) for p in paths])
    pts = desc = None
    if os.path.exists(cache_file):
        z = np.load(cache_file)
        if np.array_equal(z["names"], names):
            o = z["offs"]
            pts_arr = z["pts"]
            desc_arr = z["desc"].astype(np.float32)
            pts = [pts_arr[a:b] for a, b in zip(o, o[1:])]
            desc = [desc_arr[a:b] for a, b in zip(o, o[1:])]
    if pts is None:
        pts, desc = features(paths, size, cache_file)

    obj = CIS.__new__(CIS)
    obj.paths, obj.size, obj.T = paths, size, T
    raw, obj.F = map(np.stack, zip(*(mean_desc(d) for d in desc)))
    obj.pts, obj.desc = pts, desc
    obj.delta = raw.max(1)
    obj.levels, obj.build_times = build_cid(obj.F, obj.delta, level_sizes(len(paths)), key, None)
    obj.L = [len(lv).bit_length() - 1 for lv in obj.levels]
    obj.where = {int(i): (u, v) for u, lv in enumerate(obj.levels) for v, i in enumerate(lv)}
    obj._retriever = None
    return obj


def pick_stratified_ids(levels: list[np.ndarray], n: int) -> list[int]:
    """Deterministically pick n image IDs stratified across CID levels (0 = all)."""
    if n <= 0:
        return [int(g) for lv in levels for g in lv]
    total = sum(len(lv) for lv in levels)
    n = min(n, total)
    raw = [len(lv) * n / total for lv in levels]
    counts = [int(x) for x in raw]
    # Ensure non-empty representation for each level when possible
    if n >= len(levels):
        for i, c in enumerate(counts):
            if c == 0 and len(levels[i]) > 0:
                counts[i] = 1
        while sum(counts) > n:
            idx = max(range(len(counts)), key=lambda i: counts[i])
            counts[idx] -= 1
    rem = n - sum(counts)
    order = sorted(range(len(levels)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order:
        if rem <= 0:
            break
        if counts[i] < len(levels[i]):
            counts[i] += 1
            rem -= 1
    picked: list[int] = []
    for lv, c in zip(levels, counts):
        if c > 0:
            sel = np.linspace(0, len(lv) - 1, c).astype(int)
            picked.extend(int(lv[idx]) for idx in sel)
    return picked


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def compute_message_metrics(orig_text: str, dec_bytes: bytes | None) -> dict[str, float]:
    orig_bytes = orig_text.encode("utf-8")
    if dec_bytes is None:
        return {"ber": 1.0, "cer": 1.0, "emrr": 0.0}
    b_orig = "".join(f"{x:08b}" for x in orig_bytes)
    b_dec = "".join(f"{x:08b}" for x in dec_bytes)
    max_bits = max(len(b_orig), len(b_dec), 1)
    b_orig_p = b_orig.ljust(max_bits, "0")
    b_dec_p = b_dec.ljust(max_bits, "0")
    bit_errs = sum(c1 != c2 for c1, c2 in zip(b_orig_p, b_dec_p))
    ber = bit_errs / max_bits

    dec_text = dec_bytes.decode("utf-8", "replace")
    cer = levenshtein(orig_text, dec_text) / max(len(orig_text), len(dec_text), 1)
    emrr = 1.0 if dec_bytes == orig_bytes else 0.0
    return {"ber": ber, "cer": cer, "emrr": emrr}


def _safe_name(attack_name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in attack_name)


def prepare_attacked_cache(
    paths: list[str],
    needed_ids: list[int],
    attack_names: list[str],
    cache_dir: str,
) -> None:
    """Load or deterministically generate & cache attacked test images (lossless PNG inside per-attack .npz)."""
    os.makedirs(cache_dir, exist_ok=True)
    orig_imgs: dict[int, np.ndarray] = {}
    needed_set = sorted(set(needed_ids))

    for atk in attack_names:
        fpath = os.path.join(cache_dir, f"{_safe_name(atk)}.npz")
        existing_keys: set[str] = set()
        if os.path.exists(fpath):
            with np.load(fpath) as z:
                existing_keys = set(z.files)

        missing = [gid for gid in needed_set if f"img_{gid}" not in existing_keys]
        if not missing:
            continue

        existing: dict[str, np.ndarray] = {}
        if existing_keys:
            with np.load(fpath) as z:
                existing = {k: z[k] for k in z.files}

        for gid in missing:
            if gid not in orig_imgs:
                orig_imgs[gid] = imread(paths[gid])
            img = apply_attack(orig_imgs[gid], atk, image_id=gid, trial=0)
            ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError(f"PNG encode failed for {gid} / {atk}")
            existing[f"img_{gid}"] = buf.ravel()

        np.savez(fpath, **existing)


def load_attack_images(cache_dir: str, attack_name: str, needed_ids: list[int]) -> dict[int, np.ndarray]:
    """Decode cached attacked images for a single attack on demand."""
    fpath = os.path.join(cache_dir, f"{_safe_name(attack_name)}.npz")
    with np.load(fpath) as z:
        out = {}
        for gid in needed_ids:
            img = cv2.imdecode(z[f"img_{gid}"], cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Corrupted cached image img_{gid} in {fpath}")
            out[gid] = img
        return out


# ---------------- Worker pool for classical SIFT methods (baseline / tier1) ----------------
_WORKER: dict[str, Any] = {}


def _worker_init(method: str, image_dir: str, size: int, key: int, T: float, shortlist: int, min_match: int):
    cv2.setNumThreads(1)
    cis_obj = load_cis_fast(image_dir, size, key, T)
    if method == "baseline":
        ret = cis_obj.retriever()
        _WORKER.update({"method": method, "cis": cis_obj, "ret": ret, "size": size})
    elif method == "tier1":
        from modern.retrievers import RootSIFTRetriever
        ret = RootSIFTRetriever.from_cis(
            image_dir=image_dir,
            cis_obj=cis_obj,
            max_side=size,
            T=T,
            shortlist=shortlist,
            min_match=min_match,
        )
        _WORKER.update({"method": method, "cis": cis_obj, "ret": ret})
    else:
        raise ValueError(f"Unsupported worker method: {method}")


def _worker_query_attack(task: tuple[str, list[int], str]) -> list[tuple[int, str, int, float, float, bool, int, float]]:
    atk, gids, cache_dir = task
    fpath = os.path.join(cache_dir, f"{_safe_name(atk)}.npz")
    method = _WORKER["method"]
    ret = _WORKER["ret"]
    rows = []
    with np.load(fpath) as z:
        for gid in gids:
            img = cv2.imdecode(z[f"img_{gid}"], cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Corrupted cached image img_{gid} in {fpath}")
            t0 = time.perf_counter()
            if method == "baseline":
                pred_id, J, _ = ret.query(prep(img, _WORKER["size"]))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                rows.append((gid, atk, int(pred_id), float(J), 0.0, False, 1, dt_ms))
            else:
                qr = ret.query(img)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                rows.append((gid, atk, qr.pred_id, qr.score, qr.second_score, qr.is_erasure, qr.stage_used, dt_ms))
            del img
    return rows


def run_benchmark(args: argparse.Namespace, method: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    cis_obj = load_cis_fast(args.images, args.size, args.key, args.T)
    eval_ids = pick_stratified_ids(cis_obj.levels, args.n)
    attack_names = list(ATTACKS.keys())

    # Prepare payloads and codec
    if method == "baseline":
        encoded_payloads: dict[str, dict[str, Any]] = {}
        for pname, ptext in PAYLOADS.items():
            ids, pairs, repeats = cis_obj.hide(ptext)
            encoded_payloads[pname] = {"text": ptext, "ids": ids, "pairs": pairs, "repeats": repeats}
        codec = None
    else:
        from modern.codecs import RSErasureCodec
        codec = RSErasureCodec(cis_obj.levels, parity_frac=args.parity_frac, min_nsym=args.min_nsym, key=args.key)
        encoded_payloads = {}
        for pname, ptext in PAYLOADS.items():
            ids, meta = codec.encode(ptext.encode("utf-8"))
            encoded_payloads[pname] = {"text": ptext, "ids": ids, "meta": meta}

    all_needed_ids = sorted(set(eval_ids) | {gid for p in encoded_payloads.values() for gid in p["ids"]})
    ds_name = os.path.basename(os.path.normpath(args.images))
    base_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
    atk_cache_dir = os.path.join(base_cache, f"attacked_{ds_name}_{args.size}")
    ckpt_dir = os.path.join(base_cache, f"ckpt_{ds_name}_{method}_n{args.n}_{args.size}_k{args.key}")
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"[{method}] Preparing deterministic attacked image cache for {len(all_needed_ids)} unique IDs x {len(attack_names)} attacks...", file=sys.stderr, flush=True)
    prepare_attacked_cache(cis_obj.paths, all_needed_ids, attack_names, atk_cache_dir)

    # Deduplicated query lookup: (gid, atk) -> dict, loaded from per-attack checkpoints where available
    query_cache: dict[tuple[int, str], dict[str, Any]] = {}
    pending_attacks: list[str] = []
    for atk in attack_names:
        ckpt_file = os.path.join(ckpt_dir, f"{_safe_name(atk)}.json")
        if os.path.exists(ckpt_file):
            with open(ckpt_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if all(str(gid) in saved for gid in all_needed_ids):
                for gid in all_needed_ids:
                    query_cache[(gid, atk)] = saved[str(gid)]
                continue
        pending_attacks.append(atk)

    if not pending_attacks:
        print(f"[{method}] All {len(attack_names)} attacks loaded from checkpoint!", file=sys.stderr, flush=True)
    elif method in ("baseline", "tier1") and args.workers > 1:
        print(f"[{method}] Running {len(all_needed_ids)} IDs x {len(pending_attacks)} pending attacks on {args.workers} workers...", file=sys.stderr, flush=True)
        tasks = [(atk, all_needed_ids, atk_cache_dir) for atk in pending_attacks]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_init,
            initargs=(method, args.images, args.size, args.key, args.T, args.shortlist, args.min_match),
        ) as ex:
            for done_idx, batch in enumerate(ex.map(_worker_query_attack, tasks), 1):
                atk_name = batch[0][1]
                ckpt_payload = {}
                for gid, atk, pred_id, score, second_score, is_erasure, stage_used, dt_ms in batch:
                    rec = {
                        "pred_id": pred_id,
                        "score": score,
                        "second_score": second_score,
                        "is_erasure": is_erasure,
                        "stage_used": stage_used,
                        "latency_ms": dt_ms,
                    }
                    query_cache[(gid, atk)] = rec
                    ckpt_payload[str(gid)] = rec
                with open(os.path.join(ckpt_dir, f"{_safe_name(atk_name)}.json"), "w", encoding="utf-8") as f:
                    json.dump(ckpt_payload, f)
                if done_idx % 2 == 0 or done_idx == len(tasks):
                    print(f"  [{method}] {done_idx}/{len(tasks)} pending attacks ({time.perf_counter() - t_start:.1f}s)", file=sys.stderr, flush=True)
    else:
        # Single-process path (used for tier2 with PyTorch/FAISS or --workers 1)
        if method == "baseline":
            ret = cis_obj.retriever()
            query_fn = lambda im: (
                lambda r, t0: {
                    "pred_id": int(r[0]),
                    "score": float(r[1]),
                    "second_score": 0.0,
                    "is_erasure": False,
                    "stage_used": 1,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                }
            )(ret.query(prep(im, args.size)), time.perf_counter())
        elif method == "tier1":
            from modern.retrievers import RootSIFTRetriever
            ret = RootSIFTRetriever.from_cis(
                image_dir=args.images,
                cis_obj=cis_obj,
                max_side=args.size,
                T=args.T,
                shortlist=args.shortlist,
                min_match=args.min_match,
            )

            def query_fn(im):
                qr = ret.query(im)
                return {
                    "pred_id": qr.pred_id,
                    "score": qr.score,
                    "second_score": qr.second_score,
                    "is_erasure": qr.is_erasure,
                    "stage_used": qr.stage_used,
                    "latency_ms": qr.latency_ms,
                }
        elif method == "tier2":
            from modern.retrievers import NeuralCascadeRetriever
            ret = NeuralCascadeRetriever.from_paths(
                image_dir=args.images,
                paths=cis_obj.paths,
                ids=np.concatenate(cis_obj.levels),
                max_side=args.size,
                backbone=args.backbone,
                tau_stage1=args.tau_stage1,
                top_k=args.shortlist,
                min_match=args.min_match,
            )
            query_fn = None
        else:
            raise ValueError(f"Unknown method: {method}")

        print(f"[{method}] Running {len(all_needed_ids)} IDs x {len(pending_attacks)} pending attacks (single-process)...", file=sys.stderr, flush=True)
        for idx, atk in enumerate(pending_attacks, 1):
            fpath = os.path.join(atk_cache_dir, f"{_safe_name(atk)}.npz")
            ckpt_payload = {}
            if method == "tier2":
                imgs_list: list[np.ndarray] = []
                with np.load(fpath) as z:
                    for gid in all_needed_ids:
                        img = cv2.imdecode(z[f"img_{gid}"], cv2.IMREAD_COLOR)
                        if img is None:
                            raise ValueError(f"Corrupted cached image img_{gid} in {fpath}")
                        imgs_list.append(img)
                qrs = ret.query_batch(imgs_list, batch_size=32)
                del imgs_list
                for gid, qr in zip(all_needed_ids, qrs):
                    rec = {
                        "pred_id": qr.pred_id,
                        "score": qr.score,
                        "second_score": qr.second_score,
                        "is_erasure": qr.is_erasure,
                        "stage_used": qr.stage_used,
                        "latency_ms": qr.latency_ms,
                        "delta_s": qr.delta_s,
                        "s1_pred_id": qr.s1_pred_id,
                    }
                    query_cache[(gid, atk)] = rec
                    ckpt_payload[str(gid)] = rec
            else:
                with np.load(fpath) as z:
                    for gid in all_needed_ids:
                        img = cv2.imdecode(z[f"img_{gid}"], cv2.IMREAD_COLOR)
                        if img is None:
                            raise ValueError(f"Corrupted cached image img_{gid} in {fpath}")
                        rec = query_fn(img)
                        del img
                        query_cache[(gid, atk)] = rec
                        ckpt_payload[str(gid)] = rec
            with open(os.path.join(ckpt_dir, f"{_safe_name(atk)}.json"), "w", encoding="utf-8") as f:
                json.dump(ckpt_payload, f)
            if idx % 2 == 0 or idx == len(pending_attacks):
                print(f"  [{method}] {idx}/{len(pending_attacks)} pending attacks ({time.perf_counter() - t_start:.1f}s)", file=sys.stderr, flush=True)

    # Layer 1: Per-Image Full-DB Retrieval & Cross-Level Misclassification
    per_image_rows = []
    delta_s_correct: list[float] = []
    delta_s_wrong: list[float] = []
    for atk in attack_names:
        for gid in eval_ids:
            q = query_cache[(gid, atk)]
            true_lv = cis_obj.where[gid][0]
            pred_lv = cis_obj.where[q["pred_id"]][0]
            ok = int(q["pred_id"] == gid)
            cross_lv = int(pred_lv != true_lv)
            per_image_rows.append(
                {
                    "attack": atk,
                    "image_id": gid,
                    "pred_id": q["pred_id"],
                    "true_level": true_lv,
                    "pred_level": pred_lv,
                    "correct": ok,
                    "cross_level": cross_lv,
                    "score": q["score"],
                    "second_score": q["second_score"],
                    "is_erasure": int(q["is_erasure"]),
                    "stage_used": q["stage_used"],
                    "latency_ms": q["latency_ms"],
                }
            )
            if method == "tier2":
                if q.get("delta_s") is not None and q.get("s1_pred_id") is not None:
                    s1_ok = int(q["s1_pred_id"]) == gid
                    (delta_s_correct if s1_ok else delta_s_wrong).append(float(q["delta_s"]))
                elif q["stage_used"] == 1:
                    ds = float(q["score"]) - float(q["second_score"])
                    (delta_s_correct if ok else delta_s_wrong).append(ds)

    # Layer 2: End-to-End Message Recovery
    e2e_rows = []
    for atk in attack_names:
        for pname, pinfo in encoded_payloads.items():
            tx_ids = pinfo["ids"]
            q_seq = [query_cache[(gid, atk)] for gid in tx_ids]
            if method == "baseline":
                rx_pairs = [cis_obj.where[q["pred_id"]] for q in q_seq]
                dec_text = bits_to_text(unhide(rx_pairs, cis_obj.L))
                dec_bytes = dec_text.encode("utf-8")
                crc_ok = 1
                erasures = 0
            else:
                rx_ids = [q["pred_id"] for q in q_seq]
                erasure_flags = [bool(q["is_erasure"]) for q in q_seq]
                confidences = [float(q["score"]) - float(q["second_score"]) for q in q_seq]
                dec_bytes, decode_info = codec.decode(rx_ids, erasure_flags, pinfo["meta"], confidences=confidences)
                crc_ok = int(decode_info["crc_ok"])
                erasures = int(decode_info["num_image_erasures"])

            m = compute_message_metrics(pinfo["text"], dec_bytes)
            e2e_rows.append(
                {
                    "attack": atk,
                    "payload": pname,
                    "num_images": len(tx_ids),
                    "erasures": erasures,
                    "crc_ok": crc_ok,
                    "ber": m["ber"],
                    "cer": m["cer"],
                    "emrr": m["emrr"],
                }
            )

    # Save CSVs and summary JSON
    os.makedirs(args.out, exist_ok=True)
    tag = f"e2e_{method}_n{args.n}"
    with open(os.path.join(args.out, f"{tag}_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        w.writeheader()
        w.writerows(per_image_rows)

    with open(os.path.join(args.out, f"{tag}_messages.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(e2e_rows[0].keys()))
        w.writeheader()
        w.writerows(e2e_rows)

    summary = summarize_results(method, args, eval_ids, per_image_rows, e2e_rows, delta_s_correct, delta_s_wrong, time.perf_counter() - t_start)
    with open(os.path.join(args.out, f"{tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_summary(summary)
    return summary


def summarize_results(
    method: str,
    args: argparse.Namespace,
    eval_ids: list[int],
    per_image_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    delta_s_correct: list[float],
    delta_s_wrong: list[float],
    elapsed_s: float,
) -> dict[str, Any]:
    by_atk_img: dict[str, list[dict[str, Any]]] = {}
    for r in per_image_rows:
        by_atk_img.setdefault(r["attack"], []).append(r)

    by_atk_msg: dict[str, list[dict[str, Any]]] = {}
    for r in e2e_rows:
        by_atk_msg.setdefault(r["attack"], []).append(r)

    def agg(rows_img: list[dict[str, Any]], rows_msg: list[dict[str, Any]]) -> dict[str, float]:
        errs = [r for r in rows_img if r["correct"] == 0]
        return {
            "per_image_acc": 100.0 * float(np.mean([r["correct"] for r in rows_img])),
            "cross_level_rate": 100.0 * float(np.mean([r["cross_level"] for r in rows_img])),
            "cross_level_given_err": 100.0 * float(np.mean([r["cross_level"] for r in errs])) if errs else 0.0,
            "erasure_rate": 100.0 * float(np.mean([r["is_erasure"] for r in rows_img])),
            "stage2_rate": 100.0 * float(np.mean([r["stage_used"] == 2 for r in rows_img])),
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in rows_img])),
            "ber": float(np.mean([r["ber"] for r in rows_msg])),
            "cer": float(np.mean([r["cer"] for r in rows_msg])),
            "emrr": 100.0 * float(np.mean([r["emrr"] for r in rows_msg])),
        }

    overall = agg(per_image_rows, e2e_rows)
    by_category = {}
    for cat, names in CATEGORIES.items():
        r_img = [r for k in names for r in by_atk_img[k]]
        r_msg = [r for k in names for r in by_atk_msg[k]]
        by_category[cat] = agg(r_img, r_msg)

    by_attack = {k: agg(by_atk_img[k], by_atk_msg[k]) for k in ATTACKS}

    by_payload = {}
    for pname in PAYLOADS:
        r_msg = [r for r in e2e_rows if r["payload"] == pname]
        by_payload[pname] = {
            "num_images": int(r_msg[0]["num_images"]),
            "ber": float(np.mean([r["ber"] for r in r_msg])),
            "cer": float(np.mean([r["cer"] for r in r_msg])),
            "emrr": 100.0 * float(np.mean([r["emrr"] for r in r_msg])),
        }

    # Margin histogram summary for Tier 2 calibration
    margin_stats = {}
    if delta_s_correct or delta_s_wrong:
        bins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25, 1.0]
        tau = float(args.tau_stage1)
        h_ok = np.histogram(delta_s_correct, bins=bins)[0].tolist() if delta_s_correct else [0] * (len(bins) - 1)
        h_bad = np.histogram(delta_s_wrong, bins=bins)[0].tolist() if delta_s_wrong else [0] * (len(bins) - 1)
        s1_acc_ok = sum(1 for x in delta_s_correct if x >= tau)
        s1_acc_bad = sum(1 for x in delta_s_wrong if x >= tau)
        s1_acc_total = s1_acc_ok + s1_acc_bad
        margin_stats = {
            "bins": bins,
            "correct_counts": h_ok,
            "wrong_counts": h_bad,
            "correct_mean": float(np.mean(delta_s_correct)) if delta_s_correct else 0.0,
            "wrong_mean": float(np.mean(delta_s_wrong)) if delta_s_wrong else 0.0,
            "stage1_accepted_total": s1_acc_total,
            "stage1_false_accepts": s1_acc_bad,
            "stage1_false_accept_rate": (100.0 * s1_acc_bad / s1_acc_total) if s1_acc_total > 0 else 0.0,
        }

    return {
        "method": method,
        "dataset": args.images,
        "n_eval_images": len(eval_ids),
        "n_attacks": len(ATTACKS),
        "elapsed_s": round(elapsed_s, 2),
        "config": {
            "size": args.size,
            "key": args.key,
            "T": args.T,
            "shortlist": args.shortlist,
            "min_match": args.min_match,
            "backbone": args.backbone,
            "tau_stage1": args.tau_stage1,
            "parity_frac": args.parity_frac,
            "min_nsym": args.min_nsym,
        },
        "overall": overall,
        "by_category": by_category,
        "by_payload": by_payload,
        "by_attack": by_attack,
        "margin_stats": margin_stats,
    }


def print_summary(s: dict[str, Any]) -> None:
    o = s["overall"]
    print(f"\n=== {s['method'].upper()} (n={s['n_eval_images']}, {s['elapsed_s']}s) ===")
    print(
        f"Overall: Per-Img Acc={o['per_image_acc']:.2f}% | Cross-Level={o['cross_level_rate']:.2f}% "
        f"| Erasure={o['erasure_rate']:.2f}% | Stage2={o['stage2_rate']:.2f}% "
        f"| BER={o['ber']:.4f} | CER={o['cer']:.4f} | EMRR={o['emrr']:.2f}% | Latency={o['mean_latency_ms']:.1f} ms"
    )
    for cat, m in s["by_category"].items():
        print(
            f"  {cat:<14} Acc={m['per_image_acc']:6.2f}%  CrossLv={m['cross_level_rate']:5.2f}%  "
            f"BER={m['ber']:.4f}  CER={m['cer']:.4f}  EMRR={m['emrr']:6.2f}%  Lat={m['mean_latency_ms']:5.1f}ms"
        )
    for pname, pm in s["by_payload"].items():
        print(f"  Payload {pname:<11} ({pm['num_images']:3d} imgs): BER={pm['ber']:.4f}  CER={pm['cer']:.4f}  EMRR={pm['emrr']:6.2f}%")


def write_comparison_report(summaries: dict[str, dict[str, Any]], report_path: str) -> None:
    """Write unified comparison report in Markdown comparing baseline, tier1, and tier2."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    methods = [m for m in ("baseline", "tier1", "tier2") if m in summaries]
    if not methods:
        raise ValueError("No summaries provided to write_comparison_report")

    lines = [
        "# 2026 Modern Upgrade Benchmark Report: Coverless Image Steganography",
        "",
        f"**Dataset:** `{summaries[methods[0]]['dataset']}` (Full-DB 1-out-of-500 retrieval, deterministic `--n {summaries[methods[0]]['n_eval_images']}` stratified split, all {summaries[methods[0]]['n_attacks']} attacks in `attacks.py`)",
        "",
        "## 1. Overall Full-DB End-to-End Comparison",
        "",
        "| Method | Per-Image Full-DB Acc | Cross-Level Misclass. | BER | CER | EMRR | Mean Latency (ms) | Stage-2 Trigger Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "baseline": "Baseline (Meng et al. 2026)",
        "tier1": "Tier 1 (Aspect + RootSIFT + MAGSAC++ + RS-Erasure)",
        "tier2": "Tier 2 (DINO + FAISS + Margin-Gated XFeat/LightGlue + RS-Erasure)",
    }
    for m in methods:
        o = summaries[m]["overall"]
        s2 = f"{o['stage2_rate']:.2f}%" if m == "tier2" else "-"
        lines.append(
            f"| {labels[m]} | {o['per_image_acc']:.2f}% | {o['cross_level_rate']:.2f}% | "
            f"{o['ber']:.4f} | {o['cer']:.4f} | {o['emrr']:.2f}% | {o['mean_latency_ms']:.1f} | {s2} |"
        )

    lines.extend(["", "## 2. Breakdown by Attack Category", ""])
    lines.append("| Category | " + " | ".join(f"{m.upper()} Acc / EMRR" for m in methods) + " |")
    lines.append("|---|" + "|".join("---:" for _ in methods) + "|")
    for cat in ("WHITE", "GEOMETRIC", "NON_GEOMETRIC", "BLACK", "MIXED", "HYBRID", "SOCIAL"):
        vals = " | ".join(
            f"{summaries[m]['by_category'][cat]['per_image_acc']:.2f}% / {summaries[m]['by_category'][cat]['emrr']:.2f}%"
            for m in methods
        )
        lines.append(f"| {cat} | {vals} |")

    lines.extend(["", "## 3. Breakdown by Test Payload", ""])
    lines.append("| Payload | " + " | ".join(f"{m.upper()} Imgs / BER / EMRR" for m in methods) + " |")
    lines.append("|---|" + "|".join("---:" for _ in methods) + "|")
    for pname in PAYLOADS:
        vals = " | ".join(
            f"{summaries[m]['by_payload'][pname]['num_images']} / {summaries[m]['by_payload'][pname]['ber']:.4f} / {summaries[m]['by_payload'][pname]['emrr']:.2f}%"
            for m in methods
        )
        lines.append(f"| `{pname}` | {vals} |")

    base_key = "baseline" if "baseline" in summaries else methods[0]
    hardest = sorted(
        ATTACKS.keys(),
        key=lambda k: (summaries[base_key]["by_attack"][k]["per_image_acc"], summaries[base_key]["by_attack"][k]["emrr"]),
    )[:10]

    lines.extend(["", "## 4. Top-10 Hardest Attacks for Baseline vs. Upgrades", ""])
    lines.append("| Attack | " + " | ".join(f"{m.upper()} Acc / EMRR" for m in methods) + " |")
    lines.append("|---|" + "|".join("---:" for _ in methods) + "|")
    for atk in hardest:
        vals = " | ".join(
            f"{summaries[m]['by_attack'][atk]['per_image_acc']:.2f}% / {summaries[m]['by_attack'][atk]['emrr']:.2f}%"
            for m in methods
        )
        lines.append(f"| {atk} | {vals} |")

    if "tier2" in summaries and summaries["tier2"].get("margin_stats"):
        ms = summaries["tier2"]["margin_stats"]
        far_line = ""
        if "stage1_false_accept_rate" in ms:
            far_line = (
                f"- Stage-1 accepted (`delta_s >= tau_stage1`): `{ms['stage1_accepted_total']}` queries, "
                f"false accepts = `{ms['stage1_false_accepts']}` (`{ms['stage1_false_accept_rate']:.2f}%`)"
            )
        lines.extend([
            "",
            "## 5. Tier-2 Stage-1 Margin (`delta_s`) Calibration Diagnostics",
            "",
            f"- `tau_stage1`: `{summaries['tier2']['config']['tau_stage1']}`, backbone: `{summaries['tier2']['config']['backbone']}`",
            f"- All Stage-1 predictions mean `delta_s`: correct = `{ms['correct_mean']:.4f}`, incorrect = `{ms['wrong_mean']:.4f}`",
            *([far_line] if far_line else []),
            f"- Histogram bins: `{ms['bins']}`",
            f"- Correct Stage-1 counts: `{ms['correct_counts']}`",
            f"- Incorrect Stage-1 counts: `{ms['wrong_counts']}`",
        ])

    notes: list[str] = ["", "## 6. Observed Failure Modes & Recommended Next Tuning Steps", ""]
    if "baseline" in summaries:
        bo = summaries["baseline"]["overall"]
        notes.append(
            f"- **Bit-Slip Collapse in Baseline:** Baseline achieves `{bo['per_image_acc']:.2f}%` full-DB per-image accuracy "
            f"with `{bo['cross_level_rate']:.2f}%` cross-level misclassification (`{bo['cross_level_given_err']:.1f}%` of errors cross levels), "
            f"dragging exact message recovery down to `{bo['emrr']:.2f}%` EMRR (`BER={bo['ber']:.4f}`)."
        )
    if "tier1" in summaries and "baseline" in summaries:
        bo = summaries["baseline"]["overall"]
        t1 = summaries["tier1"]["overall"]
        notes.append(
            f"- **Tier-1 Zero-DL Gain:** Aspect-preserving `RootSIFT` + debiased shortlist (`K=15`) + `USAC_MAGSAC` + `RSErasureCodec` "
            f"lifts full-DB accuracy from `{bo['per_image_acc']:.2f}%` to `{t1['per_image_acc']:.2f}%` (`{t1['per_image_acc'] - bo['per_image_acc']:+.2f} pp`) "
            f"and EMRR from `{bo['emrr']:.2f}%` to `{t1['emrr']:.2f}%` (`{t1['emrr'] - bo['emrr']:+.2f} pp`) at `{t1['mean_latency_ms']:.1f} ms/img`."
        )
    if "tier2" in summaries:
        t2 = summaries["tier2"]["overall"]
        t2_blk = summaries["tier2"]["by_category"]["BLACK"]
        t2_hyb = summaries["tier2"]["by_category"]["HYBRID"]
        ms = summaries["tier2"].get("margin_stats", {})
        far_str = f", Stage-1 false-accept rate = `{ms['stage1_false_accept_rate']:.2f}%`" if "stage1_false_accept_rate" in ms else ""
        notes.append(
            f"- **Tier-2 Neural Cascade Efficiency & Hard Attacks:** Stage 2 (`XFeat` + `LightGlue` + `USAC_MAGSAC`) triggered on only "
            f"`{t2['stage2_rate']:.2f}%` of queries (bypassing Stage 2 on `{100.0 - t2['stage2_rate']:.2f}%`{far_str}), reaching "
            f"`{t2['per_image_acc']:.2f}%` overall full-DB Acc / `{t2['emrr']:.2f}%` EMRR (`BLACK`: `{t2_blk['per_image_acc']:.2f}%` Acc / `{t2_blk['emrr']:.2f}%` EMRR; "
            f"`HYBRID`: `{t2_hyb['per_image_acc']:.2f}%` Acc / `{t2_hyb['emrr']:.2f}%` EMRR) at `{t2['mean_latency_ms']:.1f} ms/img`."
        )
    notes.append(
        "- **Recommended Next Tuning Steps:** Calibrate `tau_stage1` (e.g., sweep `0.04`–`0.12`) against the logged `delta_s` histograms "
        "to optimize Stage-2 trigger rate vs. false-accept rate, and explore adaptive `parity_frac` (20%–40%) for high-noise hybrid channels."
    )
    notes.append("")
    lines.extend(notes)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {report_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/voc500")
    ap.add_argument("--method", choices=["baseline", "tier1", "tier2", "all"], default="baseline")
    ap.add_argument("--n", type=int, default=40, help="stratified eval images (0 = all)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--key", type=int, default=0)
    ap.add_argument("--T", type=float, default=0.7)
    ap.add_argument("--shortlist", type=int, default=15)
    ap.add_argument("--min-match", type=int, default=10)
    ap.add_argument("--backbone", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--tau-stage1", type=float, default=0.08)
    ap.add_argument("--parity-frac", type=float, default=0.30)
    ap.add_argument("--min-nsym", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--report", default="results/modern_upgrade_report.md")
    args = ap.parse_args()

    if args.method == "all":
        summaries = {}
        for m in ("baseline", "tier1", "tier2"):
            summaries[m] = run_benchmark(args, m)
        write_comparison_report(summaries, args.report)
    else:
        run_benchmark(args, args.method)


if __name__ == "__main__":
    main()

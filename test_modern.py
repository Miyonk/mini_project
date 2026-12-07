"""Automated pytest suite for Phase 0-2 modern upgrades in coverless image steganography."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pytest

from attacks import apply_attack, chain, jpeg, rotate
from bench_e2e import PAYLOADS, load_cis_fast
from cis import imread
from modern.codecs import RSErasureCodec
from modern.retrievers import NeuralCascadeRetriever, QueryResult, RootSIFTRetriever


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "voc500")
STOCHASTIC_ATTACKS = [
    "Gauss noise σ0.01",
    "Salt & pepper 0.01",
    "Speckle noise σ0.05",
    "Gauss + S&P + Speckle 0.001",
]


def _mp_attack_worker(task: tuple[np.ndarray, str, int, int]) -> tuple[str, int, int, bytes]:
    img, atk, image_id, trial = task
    out = apply_attack(img, atk, image_id=image_id, trial=trial)
    return atk, image_id, trial, out.tobytes()


@pytest.fixture(scope="module")
def voc_cis():
    if not os.path.isdir(DATA_DIR):
        pytest.skip(f"Dataset directory not found: {DATA_DIR}")
    return load_cis_fast(DATA_DIR, size=512, key=0, T=0.7)


@pytest.fixture(scope="module")
def tier1_retriever(voc_cis):
    return RootSIFTRetriever.from_cis(
        image_dir=DATA_DIR,
        cis_obj=voc_cis,
        max_side=512,
        T=0.7,
        shortlist=15,
        min_match=10,
    )


@pytest.fixture(scope="module")
def tier2_retriever(voc_cis):
    return NeuralCascadeRetriever.from_paths(
        image_dir=DATA_DIR,
        paths=voc_cis.paths,
        ids=np.concatenate(voc_cis.levels),
        max_side=512,
        backbone="vit_small_patch16_dinov3.lvd1689m",
        tau_stage1=0.08,
        top_k=15,
        min_match=10,
        xfeat_top_k=1024,
        batch_size=32,
    )


# ---------------- 1. Deterministic Attack RNG Tests ----------------


def test_attacks_deterministic_single_process():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(128, 160, 3), dtype=np.uint8)

    for atk in STOCHASTIC_ATTACKS:
        out1 = apply_attack(img, atk, image_id=7, trial=0)
        out2 = apply_attack(img, atk, image_id=7, trial=0)
        assert np.array_equal(out1, out2), f"Non-deterministic output for {atk}"

        out_diff_id = apply_attack(img, atk, image_id=8, trial=0)
        out_diff_trial = apply_attack(img, atk, image_id=7, trial=1)
        assert not np.array_equal(out1, out_diff_id), f"Expected distinct noise for different image_id on {atk}"
        assert not np.array_equal(out1, out_diff_trial), f"Expected distinct noise for different trial on {atk}"


def test_attacks_deterministic_multiprocessing():
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    tasks_fwd = [(img, atk, gid, 0) for gid in (3, 19) for atk in STOCHASTIC_ATTACKS]
    tasks_rev = list(reversed(tasks_fwd))

    with ProcessPoolExecutor(max_workers=2) as ex:
        res_fwd = {(a, g, t): b for a, g, t, b in ex.map(_mp_attack_worker, tasks_fwd)}
        res_rev = {(a, g, t): b for a, g, t, b in ex.map(_mp_attack_worker, tasks_rev)}

    assert res_fwd == res_rev
    for img_in, atk, gid, trial in tasks_fwd:
        local_bytes = apply_attack(img_in, atk, image_id=gid, trial=trial).tobytes()
        assert res_fwd[(atk, gid, trial)] == local_bytes


# ---------------- 2. RSErasureCodec Tests ----------------


def _make_synthetic_levels() -> list[np.ndarray]:
    # Matches VOC500 structure: [256, 128, 64, 32, 16, 4]
    sizes = [256, 128, 64, 32, 16, 4]
    levels = []
    cur = 0
    for s in sizes:
        levels.append(np.arange(cur, cur + s, dtype=np.int64))
        cur += s
    return levels


def _wrong_symbol_id(codec: RSErasureCodec, gid: int) -> int:
    orig_sym = codec.id_to_sym[int(gid)]
    alt_sym = (orig_sym + 7) % 16
    return codec.buckets[alt_sym][0]


def test_rs_codec_roundtrip_and_unique_ids():
    codec = RSErasureCodec(_make_synthetic_levels(), parity_frac=0.30, min_nsym=6, key=0)
    for pname, text in PAYLOADS.items():
        raw = text.encode("utf-8")
        ids, meta = codec.encode(raw)
        assert len(ids) == meta["num_images"]
        assert len(set(ids)) == len(ids), f"Duplicate image ID emitted for payload {pname}"
        dec, info = codec.decode(ids, [False] * len(ids), meta)
        assert dec == raw
        assert info["rs_ok"] is True
        assert info["crc_ok"] is True


def test_rs_codec_erasure_and_error_limits_and_crc_rejection():
    codec = RSErasureCodec(_make_synthetic_levels(), parity_frac=0.30, min_nsym=6, key=17)
    payload = b"Meet at dawn 042"
    ids, meta = codec.encode(payload)
    nsym = meta["nsym"]
    assert nsym >= 6

    # 1) Exact recovery at theoretical erasure limit: e == nsym corrupted bytes all flagged as erasures
    rx_ids = list(ids)
    erasure_flags = [False] * len(ids)
    for byte_idx in range(nsym):
        hi = 2 * byte_idx
        rx_ids[hi] = _wrong_symbol_id(codec, rx_ids[hi])
        erasure_flags[hi] = True
    dec, info = codec.decode(rx_ids, erasure_flags, meta)
    assert dec == payload
    assert info["rs_ok"] is True
    assert info["crc_ok"] is True

    # 2) Exact recovery at theoretical unflagged error limit: t == nsym // 2 corrupted bytes
    rx_ids_err = list(ids)
    for byte_idx in range(nsym // 2):
        hi = 2 * byte_idx
        rx_ids_err[hi] = _wrong_symbol_id(codec, rx_ids_err[hi])
    dec_err, info_err = codec.decode(rx_ids_err, [False] * len(ids), meta)
    assert dec_err == payload
    assert info_err["crc_ok"] is True

    # 3) Exceeding erasure limit (nsym + 1 corrupted bytes all flagged erased): must fail safely via CRC/RS
    rx_ids_over = list(ids)
    erasure_over = [False] * len(ids)
    for byte_idx in range(nsym + 1):
        hi = 2 * byte_idx
        rx_ids_over[hi] = _wrong_symbol_id(codec, rx_ids_over[hi])
        erasure_over[hi] = True
    dec_over, info_over = codec.decode(rx_ids_over, erasure_over, meta)
    assert dec_over is None
    assert info_over["crc_ok"] is False

    # 4) Exceeding unflagged error limit (nsym // 2 + 1 corrupted bytes): must fail safely
    rx_ids_over_err = list(ids)
    for byte_idx in range(nsym // 2 + 1):
        hi = 2 * byte_idx
        rx_ids_over_err[hi] = _wrong_symbol_id(codec, rx_ids_over_err[hi])
    dec_over_err, info_over_err = codec.decode(rx_ids_over_err, [False] * len(ids), meta)
    assert dec_over_err is None
    assert info_over_err["crc_ok"] is False


# ---------------- 3. Retriever Edge Cases (No Silent Failures) ----------------


def test_rootsift_edge_cases(tier1_retriever):
    blank_black = np.zeros((256, 256, 3), dtype=np.uint8)
    blank_white = np.full((256, 256, 3), 255, dtype=np.uint8)
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)

    for img in (blank_black, blank_white, tiny):
        qr = tier1_retriever.query(img)
        assert isinstance(qr, QueryResult)
        assert qr.is_erasure is True

    # Synthetic gallery containing a 0-keypoint image must preserve FLANN imgIdx -> self.ids mapping
    pts0 = np.zeros((0, 2), dtype=np.float32)
    desc0 = np.zeros((0, 128), dtype=np.float32)
    pts1, desc1 = tier1_retriever.pts[0], tier1_retriever.desc[0]
    pts2, desc2 = tier1_retriever.pts[1], tier1_retriever.desc[1]
    mini = RootSIFTRetriever(
        ids=[101, 202, 303],
        pts=[pts0, pts1, pts2],
        desc=[desc0, desc1, desc2],
        shortlist=3,
        min_match=10,
    )
    res = mini.query_feats(pts2, desc2)
    assert res.pred_id == 303
    assert res.is_erasure is False


def test_neural_cascade_edge_cases(tier2_retriever):
    blank_black = np.zeros((256, 256, 3), dtype=np.uint8)
    blank_white = np.full((256, 256, 3), 255, dtype=np.uint8)
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)

    for img in (blank_black, blank_white, tiny):
        qr = tier2_retriever.query(img)
        assert isinstance(qr, QueryResult)
        assert qr.is_erasure is True
        assert qr.stage_used == 2

    # Synthetic 0-keypoint gallery entry inside NeuralCascadeRetriever
    mini = NeuralCascadeRetriever(
        ids=[10, 20, 30],
        embs=tier2_retriever.embs[:3],
        kps=[np.zeros((0, 2), dtype=np.float32), tier2_retriever.kps[1], tier2_retriever.kps[2]],
        desc=[np.zeros((0, 64), dtype=np.float32), tier2_retriever.desc[1], tier2_retriever.desc[2]],
        hws=[(256, 256), tier2_retriever.hws[1], tier2_retriever.hws[2]],
        dino_model=tier2_retriever.dino_model,
        dino_transform=tier2_retriever.dino_transform,
        actual_backbone=tier2_retriever.actual_backbone,
        xfeat=tier2_retriever.xfeat,
        lg=tier2_retriever.lg,
        device=tier2_retriever.device,
        max_side=512,
        tau_stage1=2.0,  # force Stage 2 even on identical query
        top_k=3,
        min_match=10,
    )
    qr_blank = mini.query(blank_black)
    assert qr_blank.is_erasure is True


# ---------------- 4. End-to-End Tier-1 & Tier-2 Round-Trips ----------------


def test_e2e_roundtrip_tier1(voc_cis, tier1_retriever):
    codec = RSErasureCodec(voc_cis.levels, parity_frac=0.30, min_nsym=6, key=0)
    payload = b"Meet at dawn 042"
    tx_ids, meta = codec.encode(payload)
    atk = chain(jpeg(80), rotate(10))

    imgs = [atk(imread(voc_cis.paths[gid])) for gid in tx_ids]
    # Inject 2 complete blank-image erasures to exercise erasure-aware RS recovery end-to-end
    imgs[0] = np.zeros((256, 256, 3), dtype=np.uint8)
    imgs[4] = np.full((256, 256, 3), 255, dtype=np.uint8)

    qrs = [tier1_retriever.query(im) for im in imgs]
    assert qrs[0].is_erasure is True
    assert qrs[4].is_erasure is True

    rx_ids = [qr.pred_id for qr in qrs]
    erasures = [qr.is_erasure for qr in qrs]
    confs = [qr.score - qr.second_score for qr in qrs]
    dec, info = codec.decode(rx_ids, erasures, meta, confidences=confs)
    assert dec == payload
    assert info["crc_ok"] is True


def test_e2e_roundtrip_tier2(voc_cis, tier2_retriever):
    codec = RSErasureCodec(voc_cis.levels, parity_frac=0.30, min_nsym=6, key=0)
    payload = b"Meet at dawn 042"
    tx_ids, meta = codec.encode(payload)
    atk = chain(jpeg(80), rotate(10))

    imgs = [atk(imread(voc_cis.paths[gid])) for gid in tx_ids]
    # Inject 2 complete blank-image erasures to exercise erasure-aware RS recovery end-to-end
    imgs[1] = np.zeros((256, 256, 3), dtype=np.uint8)
    imgs[5] = np.full((256, 256, 3), 255, dtype=np.uint8)

    qrs = tier2_retriever.query_batch(imgs, batch_size=32)
    assert qrs[1].is_erasure is True
    assert qrs[5].is_erasure is True

    rx_ids = [qr.pred_id for qr in qrs]
    erasures = [qr.is_erasure for qr in qrs]
    confs = [qr.score - qr.second_score for qr in qrs]
    dec, info = codec.decode(rx_ids, erasures, meta, confidences=confs)
    assert dec == payload
    assert info["crc_ok"] is True

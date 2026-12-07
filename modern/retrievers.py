"""Modern visual retrievers (Tier 1: RootSIFT+MAGSAC++, Tier 2: DINO+FAISS+XFeat/LightGlue)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import sys
import time
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np

from cis import imread


@dataclass
class QueryResult:
    pred_id: int
    score: float
    second_score: float
    is_erasure: bool
    stage_used: int
    latency_ms: float
    delta_s: float | None = None
    s1_pred_id: int | None = None


def prep_aspect(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Aspect-ratio-preserving resize scaling max(h, w) -> max_side."""
    h, w = img.shape[:2]
    if max(h, w) == 0:
        raise ValueError("Empty image passed to prep_aspect")
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


_sift = None


def rootsift(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract SIFT keypoints and Hellinger-normalized RootSIFT descriptors."""
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    kps, desc = _sift.detectAndCompute(gray, None)
    if desc is None or len(desc) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    pts = np.float32([k.pt for k in kps])
    desc = desc.astype(np.float32)
    desc /= desc.sum(axis=1, keepdims=True) + 1e-7
    desc = np.sqrt(desc)
    return pts, desc


def _dataset_hash(paths: Sequence[str]) -> str:
    h = hashlib.blake2b(digest_size=8)
    for p in paths:
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def load_or_extract_rootsift(
    image_dir: str,
    paths: Sequence[str],
    max_side: int = 512,
    cache_dir: str | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract or load cached RootSIFT features using aspect-ratio-preserving preprocessing."""
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
    ds_name = os.path.basename(os.path.normpath(image_dir))
    dhash = _dataset_hash(paths)
    cache_file = os.path.join(cache_dir, f"{ds_name}_{dhash}_rootsift_aspect{max_side}.npz")
    names = np.array([os.path.basename(p) for p in paths])

    if os.path.exists(cache_file):
        with np.load(cache_file) as z:
            if np.array_equal(z["names"], names):
                offs = z["offs"]
                pts_all = z["pts"]
                desc_all = z["desc"].astype(np.float32)
                return (
                    [pts_all[a:b] for a, b in zip(offs, offs[1:])],
                    [desc_all[a:b] for a, b in zip(offs, offs[1:])],
                )

    pts_list: list[np.ndarray] = []
    desc_list: list[np.ndarray] = []
    for i, p in enumerate(paths):
        kp, d = rootsift(prep_aspect(imread(p), max_side))
        pts_list.append(kp)
        desc_list.append(d)
        if (i + 1) % 100 == 0:
            print(f"  RootSIFT {i + 1}/{len(paths)}", flush=True)

    os.makedirs(cache_dir, exist_ok=True)
    offs = np.cumsum([0] + [len(d) for d in desc_list])
    pts_cat = np.concatenate(pts_list) if offs[-1] > 0 else np.zeros((0, 2), np.float32)
    desc_cat = (
        np.concatenate(desc_list).astype(np.float16) if offs[-1] > 0 else np.zeros((0, 128), np.float16)
    )
    np.savez(cache_file, names=names, offs=offs, pts=pts_cat, desc=desc_cat)
    return pts_list, desc_list


class RootSIFTRetriever:
    """Tier-1 Zero-DL retriever: Aspect-preserving RootSIFT + debiased FLANN shortlist + MAGSAC++."""

    def __init__(
        self,
        ids: Sequence[int],
        pts: list[np.ndarray],
        desc: list[np.ndarray],
        max_side: int = 512,
        T: float = 0.7,
        shortlist: int = 15,
        min_match: int = 10,
    ) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.pts = pts
        self.desc = desc
        self.max_side = int(max_side)
        self.T = float(T)
        self.shortlist = int(shortlist)
        self.min_match = int(min_match)
        self.num_kps = np.array([max(1, len(d)) for d in desc], dtype=np.float32)

        # Handle gallery images with 0 keypoints safely without breaking FLANN imgIdx mapping
        self._nonempty_idx = [i for i, d in enumerate(desc) if len(d) > 0]
        self._nonempty_arr = np.asarray(self._nonempty_idx, dtype=np.int64)
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        if self._nonempty_idx:
            self.flann.add([desc[i] for i in self._nonempty_idx])
            self.flann.train()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    @classmethod
    def from_cis(
        cls,
        image_dir: str,
        cis_obj: Any,
        max_side: int = 512,
        T: float = 0.7,
        shortlist: int = 15,
        min_match: int = 10,
    ) -> "RootSIFTRetriever":
        ids = np.concatenate(cis_obj.levels)
        pts_all, desc_all = load_or_extract_rootsift(image_dir, cis_obj.paths, max_side=max_side)
        return cls(
            ids=ids,
            pts=[pts_all[int(i)] for i in ids],
            desc=[desc_all[int(i)] for i in ids],
            max_side=max_side,
            T=T,
            shortlist=shortlist,
            min_match=min_match,
        )

    def query(self, img: np.ndarray) -> QueryResult:
        t0 = time.perf_counter()
        qp, qd = rootsift(prep_aspect(img, self.max_side))
        res = self.query_feats(qp, qd)
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def query_feats(self, qp: np.ndarray, qd: np.ndarray) -> QueryResult:
        t0 = time.perf_counter()
        if len(self.ids) == 0:
            raise ValueError("Empty gallery in RootSIFTRetriever")
        if len(qd) < 2 or not self._nonempty_idx:
            return QueryResult(
                pred_id=int(self.ids[0]),
                score=0.0,
                second_score=0.0,
                is_erasure=True,
                stage_used=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        matches = self.flann.match(qd)
        if not matches:
            return QueryResult(
                pred_id=int(self.ids[0]),
                score=0.0,
                second_score=0.0,
                is_erasure=True,
                stage_used=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        mapped_idx = self._nonempty_arr[[m.imgIdx for m in matches]]
        raw_votes = np.bincount(mapped_idx, minlength=len(self.ids)).astype(np.float32)
        debiased_votes = raw_votes / np.sqrt(self.num_kps)
        k = min(self.shortlist, len(self.ids))
        cands = np.argsort(-debiased_votes, kind="stable")[:k]

        best_idx = int(cands[0])
        best_inliers = 0
        second_inliers = 0

        for c in cands:
            c_i = int(c)
            if len(self.desc[c_i]) < 2:
                continue
            knn = self.bf.knnMatch(qd, self.desc[c_i], k=2)
            good = [p[0] for p in knn if len(p) == 2 and p[0].distance < self.T * p[1].distance]
            if len(good) < 4 or len(good) <= second_inliers:
                continue
            src = qp[[m.queryIdx for m in good]]
            dst = self.pts[c_i][[m.trainIdx for m in good]]
            _, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 5.0)
            inliers = int(mask.sum()) if mask is not None else 0
            if inliers > best_inliers:
                second_inliers = best_inliers
                best_inliers = inliers
                best_idx = c_i
            elif inliers > second_inliers:
                second_inliers = inliers

        is_erasure = (best_inliers < self.min_match) or (best_inliers == second_inliers)
        return QueryResult(
            pred_id=int(self.ids[best_idx]),
            score=float(best_inliers),
            second_score=float(second_inliers),
            is_erasure=bool(is_erasure),
            stage_used=1,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


FALLBACK_DINO_BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"


def _safe_tag(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def detect_device(device: str | None = None):
    """Auto-detect cuda / mps / cpu and configure optimal CPU threading."""
    import torch

    if device is not None:
        dev = torch.device(device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    if dev.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))
    return dev


def load_dino_backbone(backbone: str, device) -> tuple[Any, Any, str]:
    """Load DINOv3-Small (or requested timm backbone) with automatic DINOv2 fallback on auth/load error."""
    import timm

    actual_name = backbone
    try:
        model = timm.create_model(backbone, pretrained=True, num_classes=0).to(device).eval()
    except Exception as exc:
        if backbone == FALLBACK_DINO_BACKBONE:
            raise
        print(
            f"[WARNING] Failed to load '{backbone}' ({type(exc).__name__}: {exc}); "
            f"falling back to '{FALLBACK_DINO_BACKBONE}'.",
            file=sys.stderr,
            flush=True,
        )
        actual_name = FALLBACK_DINO_BACKBONE
        model = timm.create_model(actual_name, pretrained=True, num_classes=0).to(device).eval()

    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    return model, transform, actual_name


def extract_dino_batch(
    imgs: Sequence[np.ndarray],
    model: Any,
    transform: Any,
    device,
    max_side: int = 512,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract L2-normalized DINO embeddings for a sequence of BGR uint8 images in batches."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    if not imgs:
        return np.zeros((0, 0), dtype=np.float32)

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(imgs), batch_size):
            batch_imgs = imgs[start : start + batch_size]
            tensors = []
            for img in batch_imgs:
                img_p = prep_aspect(img, max_side)
                rgb = cv2.cvtColor(img_p, cv2.COLOR_BGR2RGB) if img_p.ndim == 3 else cv2.cvtColor(img_p, cv2.COLOR_GRAY2RGB)
                tensors.append(transform(Image.fromarray(rgb)))
            batch_t = torch.stack(tensors, dim=0).to(device)
            feats = model(batch_t)
            feats = F.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.detach().cpu().numpy().astype(np.float32))
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def load_or_extract_dino(
    image_dir: str,
    paths: Sequence[str],
    model: Any,
    transform: Any,
    actual_backbone: str,
    device,
    max_side: int = 512,
    batch_size: int = 32,
    cache_dir: str | None = None,
) -> np.ndarray:
    """Load or extract versioned gallery DINO embeddings cached in cache/."""
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
    ds_name = os.path.basename(os.path.normpath(image_dir))
    dhash = _dataset_hash(paths)
    safe_bb = _safe_tag(actual_backbone)
    cache_file = os.path.join(cache_dir, f"{ds_name}_{dhash}_dino_{safe_bb}_aspect{max_side}.npz")
    names = np.array([os.path.basename(p) for p in paths])

    if os.path.exists(cache_file):
        with np.load(cache_file) as z:
            if np.array_equal(z["names"], names):
                return np.ascontiguousarray(z["embs"].astype(np.float32))

    embs_chunks: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        imgs = [imread(p) for p in batch_paths]
        embs_chunks.append(
            extract_dino_batch(imgs, model, transform, device, max_side=max_side, batch_size=batch_size)
        )
        done = min(start + batch_size, len(paths))
        if done % 100 < batch_size or done == len(paths):
            print(f"  DINO ({actual_backbone}) {done}/{len(paths)}", file=sys.stderr, flush=True)

    embs = np.ascontiguousarray(np.concatenate(embs_chunks, axis=0), dtype=np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache_file, names=names, embs=embs)
    return embs


def extract_xfeat_single(
    img: np.ndarray,
    xfeat: Any,
    device,
    max_side: int = 512,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Extract XFeat keypoints (N,2), descriptors (N,64), and (H, W) with strict Kornia bounds clamping."""
    import torch

    img_p = prep_aspect(img, max_side)
    h, w = img_p.shape[:2]
    if h < 16 or w < 16 or float(img_p.std()) < 1.0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), (int(h), int(w))

    rgb = cv2.cvtColor(img_p, cv2.COLOR_BGR2RGB) if img_p.ndim == 3 else cv2.cvtColor(img_p, cv2.COLOR_GRAY2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
    with torch.inference_mode():
        out = xfeat.detectAndCompute(t)[0]

    kps = out["keypoints"].detach().cpu().numpy().astype(np.float32)
    desc = out["descriptors"].detach().cpu().numpy().astype(np.float32)
    if len(kps) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), (int(h), int(w))

    # Clamp strictly within [0, w-1] x [0, h-1] so LightGlueMatcher never raises a range check error
    kps[:, 0] = np.clip(kps[:, 0], 0.0, max(0.0, float(w - 1)))
    kps[:, 1] = np.clip(kps[:, 1], 0.0, max(0.0, float(h - 1)))
    return np.ascontiguousarray(kps, dtype=np.float32), np.ascontiguousarray(desc, dtype=np.float32), (int(h), int(w))


def load_or_extract_xfeat(
    image_dir: str,
    paths: Sequence[str],
    xfeat: Any,
    device,
    max_side: int = 512,
    xfeat_top_k: int = 1024,
    cache_dir: str | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[int, int]]]:
    """Load or extract versioned gallery XFeat features cached in cache/."""
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
    ds_name = os.path.basename(os.path.normpath(image_dir))
    dhash = _dataset_hash(paths)
    cache_file = os.path.join(cache_dir, f"{ds_name}_{dhash}_xfeat_k{xfeat_top_k}_aspect{max_side}.npz")
    names = np.array([os.path.basename(p) for p in paths])

    if os.path.exists(cache_file):
        with np.load(cache_file) as z:
            if np.array_equal(z["names"], names):
                offs = z["offs"]
                kps_all = z["kps"].astype(np.float32)
                desc_all = z["desc"].astype(np.float32)
                hws_arr = z["hws"]
                return (
                    [np.ascontiguousarray(kps_all[a:b]) for a, b in zip(offs, offs[1:])],
                    [np.ascontiguousarray(desc_all[a:b]) for a, b in zip(offs, offs[1:])],
                    [(int(hw[0]), int(hw[1])) for hw in hws_arr],
                )

    kps_list: list[np.ndarray] = []
    desc_list: list[np.ndarray] = []
    hws_list: list[tuple[int, int]] = []
    for i, p in enumerate(paths):
        kps, desc, hw = extract_xfeat_single(imread(p), xfeat, device, max_side=max_side)
        kps_list.append(kps)
        desc_list.append(desc)
        hws_list.append(hw)
        if (i + 1) % 100 == 0 or (i + 1) == len(paths):
            print(f"  XFeat {i + 1}/{len(paths)}", file=sys.stderr, flush=True)

    os.makedirs(cache_dir, exist_ok=True)
    offs = np.cumsum([0] + [len(k) for k in kps_list])
    kps_cat = np.concatenate(kps_list) if offs[-1] > 0 else np.zeros((0, 2), np.float32)
    desc_cat = (
        np.concatenate(desc_list).astype(np.float16) if offs[-1] > 0 else np.zeros((0, 64), np.float16)
    )
    hws_cat = np.asarray(hws_list, dtype=np.int32)
    np.savez(cache_file, names=names, offs=offs, kps=kps_cat, desc=desc_cat, hws=hws_cat)
    return kps_list, desc_list, hws_list


class NeuralCascadeRetriever:
    """Tier-2 2026 Neural Cascade (DINO + FAISS Stage 1 -> Margin-Gated XFeat/LightGlue + MAGSAC++ Stage 2)."""

    def __init__(
        self,
        ids: Sequence[int],
        embs: np.ndarray,
        kps: list[np.ndarray],
        desc: list[np.ndarray],
        hws: list[tuple[int, int]],
        dino_model: Any,
        dino_transform: Any,
        actual_backbone: str,
        xfeat: Any,
        lg: Any,
        device,
        max_side: int = 512,
        tau_stage1: float = 0.08,
        top_k: int = 15,
        min_match: int = 10,
        batch_size: int = 32,
    ) -> None:
        import faiss

        self.ids = np.asarray(ids, dtype=np.int64)
        if len(self.ids) == 0:
            raise ValueError("Empty gallery in NeuralCascadeRetriever")
        self.embs = np.ascontiguousarray(embs, dtype=np.float32)
        self.kps = kps
        self.desc = desc
        self.hws = hws
        self.dino_model = dino_model
        self.dino_transform = dino_transform
        self.actual_backbone = actual_backbone
        self.xfeat = xfeat
        self.lg = lg
        self.device = device
        self.max_side = int(max_side)
        self.tau_stage1 = float(tau_stage1)
        self.top_k = int(top_k)
        self.min_match = int(min_match)
        self.batch_size = int(batch_size)

        dim = int(self.embs.shape[1])
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embs)

        # Lazily populated non-inference tensors (kps_np, dg_t, laf_g, hw_g) per gallery slot
        self._gal_cache: list[Any] = [None] * len(self.ids)

    @classmethod
    def from_paths(
        cls,
        image_dir: str,
        paths: Sequence[str],
        ids: Sequence[int] | None = None,
        max_side: int = 512,
        backbone: str = "vit_small_patch16_dinov3.lvd1689m",
        tau_stage1: float = 0.08,
        top_k: int = 15,
        min_match: int = 10,
        xfeat_top_k: int = 1024,
        batch_size: int = 32,
        device: str | None = None,
        cache_dir: str | None = None,
    ) -> "NeuralCascadeRetriever":
        import kornia.feature as KF

        dev = detect_device(device)
        dino_model, dino_tfm, actual_bb = load_dino_backbone(backbone, dev)
        xfeat = KF.XFeat.from_pretrained(top_k=xfeat_top_k).to(dev).eval()
        lg = KF.LightGlueMatcher("xfeat").to(dev).eval()

        embs_all = load_or_extract_dino(
            image_dir=image_dir,
            paths=paths,
            model=dino_model,
            transform=dino_tfm,
            actual_backbone=actual_bb,
            device=dev,
            max_side=max_side,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        kps_all, desc_all, hws_all = load_or_extract_xfeat(
            image_dir=image_dir,
            paths=paths,
            xfeat=xfeat,
            device=dev,
            max_side=max_side,
            xfeat_top_k=xfeat_top_k,
            cache_dir=cache_dir,
        )

        ids_arr = np.arange(len(paths), dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)
        idx_list = [int(i) for i in ids_arr]
        return cls(
            ids=ids_arr,
            embs=embs_all[ids_arr],
            kps=[kps_all[i] for i in idx_list],
            desc=[desc_all[i] for i in idx_list],
            hws=[hws_all[i] for i in idx_list],
            dino_model=dino_model,
            dino_transform=dino_tfm,
            actual_backbone=actual_bb,
            xfeat=xfeat,
            lg=lg,
            device=dev,
            max_side=max_side,
            tau_stage1=tau_stage1,
            top_k=top_k,
            min_match=min_match,
            batch_size=batch_size,
        )

    def _get_gal_tensors(self, c_i: int):
        entry = self._gal_cache[c_i]
        if entry is not None:
            return entry
        kps_g = self.kps[c_i]
        desc_g = self.desc[c_i]
        hw_g = self.hws[c_i]
        if len(kps_g) < 4:
            self._gal_cache[c_i] = False
            return False

        import torch
        import kornia.feature as KF

        with torch.no_grad():
            kg_t = torch.from_numpy(kps_g).to(device=self.device, dtype=torch.float32)
            dg_t = torch.from_numpy(desc_g).to(device=self.device, dtype=torch.float32)
            laf_g = KF.laf_from_center_scale_ori(kg_t.unsqueeze(0))
        entry = (kps_g, dg_t, laf_g, hw_g)
        self._gal_cache[c_i] = entry
        return entry

    def _verify_stage2(
        self,
        img: np.ndarray,
        cands: np.ndarray,
        s1_pred: int,
        delta_s: float,
        stage1_ms: float,
    ) -> QueryResult:
        import torch
        import kornia.feature as KF

        t_s2 = time.perf_counter()
        kps_q, desc_q, hw_q = extract_xfeat_single(img, self.xfeat, self.device, max_side=self.max_side)
        if len(kps_q) < 4:
            dt_s2 = (time.perf_counter() - t_s2) * 1000.0
            return QueryResult(
                pred_id=s1_pred,
                score=0.0,
                second_score=0.0,
                is_erasure=True,
                stage_used=2,
                latency_ms=stage1_ms + dt_s2,
                delta_s=delta_s,
                s1_pred_id=s1_pred,
            )

        best_idx = int(cands[0])
        best_inliers = 0
        second_inliers = 0

        with torch.no_grad():
            kq_t = torch.from_numpy(kps_q).to(device=self.device, dtype=torch.float32)
            dq_t = torch.from_numpy(desc_q).to(device=self.device, dtype=torch.float32)
            laf_q = KF.laf_from_center_scale_ori(kq_t.unsqueeze(0))

            for rank, c in enumerate(cands):
                c_i = int(c)
                if c_i < 0:
                    continue
                gal = self._get_gal_tensors(c_i)
                if not gal:
                    continue
                kps_g, dg_t, laf_g, hw_g = gal
                _, idxs = self.lg(dq_t, dg_t, laf_q, laf_g, hw_q, hw_g)
                m_cnt = int(idxs.shape[0])
                if m_cnt < 4 or m_cnt <= second_inliers:
                    continue
                idx_np = idxs.detach().cpu().numpy()
                src = kps_q[idx_np[:, 0]]
                dst = kps_g[idx_np[:, 1]]
                _, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 5.0)
                inliers = int(mask.sum()) if mask is not None else 0
                if inliers > best_inliers:
                    second_inliers = best_inliers
                    best_inliers = inliers
                    best_idx = c_i
                elif inliers > second_inliers:
                    second_inliers = inliers

                # High-confidence early exit after checking at least top-5 FAISS candidates
                if rank >= 4 and best_inliers >= 60 and best_inliers >= 3 * max(second_inliers, self.min_match):
                    break

        dt_s2 = (time.perf_counter() - t_s2) * 1000.0
        is_erasure = (best_inliers < self.min_match) or (best_inliers == second_inliers)
        return QueryResult(
            pred_id=int(self.ids[best_idx]),
            score=float(best_inliers),
            second_score=float(second_inliers),
            is_erasure=bool(is_erasure),
            stage_used=2,
            latency_ms=stage1_ms + dt_s2,
            delta_s=delta_s,
            s1_pred_id=s1_pred,
        )

    def query(self, img: np.ndarray) -> QueryResult:
        return self.query_batch([img], batch_size=1)[0]

    def query_batch(self, imgs: Sequence[np.ndarray], batch_size: int | None = None) -> list[QueryResult]:
        if not imgs:
            return []
        bs = self.batch_size if batch_size is None else int(batch_size)
        k = min(self.top_k, len(self.ids))
        results: list[QueryResult] = []

        for start in range(0, len(imgs), bs):
            chunk = imgs[start : start + bs]
            t0 = time.perf_counter()
            q_embs = extract_dino_batch(
                chunk, self.dino_model, self.dino_transform, self.device, max_side=self.max_side, batch_size=len(chunk)
            )
            sims, cands = self.faiss_index.search(q_embs, k)
            stage1_ms_per_img = ((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk))

            for i, img in enumerate(chunk):
                c_row = cands[i]
                s1 = float(sims[i, 0])
                s2 = float(sims[i, 1]) if k > 1 else -1.0
                delta_s = s1 - s2
                s1_pred = int(self.ids[int(c_row[0])])
                h, w = img.shape[:2]
                low_info = (h < 16) or (w < 16) or (float(img.std()) < 1.0)

                if (not low_info) and (delta_s >= self.tau_stage1):
                    results.append(
                        QueryResult(
                            pred_id=s1_pred,
                            score=s1,
                            second_score=s2,
                            is_erasure=False,
                            stage_used=1,
                            latency_ms=stage1_ms_per_img,
                            delta_s=delta_s,
                            s1_pred_id=s1_pred,
                        )
                    )
                else:
                    results.append(self._verify_stage2(img, c_row, s1_pred, delta_s, stage1_ms_per_img))
        return results

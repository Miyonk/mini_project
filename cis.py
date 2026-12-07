"""Robust coverless image steganography with a hierarchical CID and dual SIFT.

Reproduction of Meng et al., "Toward Resisting Black-Box Attacks: A Robust Coverless Image
Steganography Based on Hierarchical CID and Dual SIFT", IEEE TDSC 23(1), 2026.
Equation numbers in comments refer to the paper.

CLI:
  python cis.py --images data/voc500 build
  python cis.py --images data/voc500 hide "meet at dawn" --out stego
  python cis.py --images data/voc500 extract stego
"""
import argparse, binascii, os, shutil, time
import cv2
import numpy as np
from sklearn.cluster import KMeans

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MIN_MATCH = 10   # paper: RANSAC runs "if the number of these points exceeds the threshold" (value not given)
SHORTLIST = 50   # most images, in vote order, whose per-image Lowe + RANSAC score is computed (sketch puts the true one up to ~45th)
STOP_J = 30      # ...stopping at the first with this many inliers; wrong images stayed at or below 20 except under dense tiled text
CRC_BITS = 16    # beyond the paper: CRC-16 of the message is hidden after it, so the receiver can verify what it decoded
REPAIR = 3       # least-confident photos (lowest J) at which every CID image is tried to repair one wrong photo


def list_images(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXTS))


def imread(path):  # imdecode handles non-ASCII Windows paths, unlike imread
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"not an image: {path}")
    return img


def prep(img, size):  # resize to W x H (Sec. III-B)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


_sift = None
def sift(img):  # eq 4 / eq 16 -> keypoint coords (N,2), descriptors (N,128)
    global _sift
    _sift = _sift or cv2.SIFT_create()
    kps, desc = _sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kps]), desc


def mean_desc(desc):
    d = desc.mean(0) if len(desc) else np.zeros(128, np.float32)  # eq 5
    return d, (d - d.min()) / (d.max() - d.min() + 1e-12)          # eq 6


def level_sizes(M):  # eqs 8, 11, 12
    if M >= 8 and M & (M - 1) == 0:  # M a power of 2: K1 = K2 = M/2
        return [M // 2, M // 2]
    sizes = []
    while M > 0 and (K := 1 << (M.bit_length() - 1)) > 2:  # stop once K_u <= 2
        sizes.append(K)
        M -= K
    return sizes


def build_cid(F, delta, sizes, key=0, filesizes=None):
    """Hierarchical CID: one array of image indices per level, sorted by delta (the mapping table, Fig. 5).
    filesizes given -> 'Single-SIFT' ablation: each level is the top-K remaining images by file size."""
    rest, levels, times, t0 = np.arange(len(F)), [], [], time.perf_counter()
    for K in sizes:
        if filesizes is None:
            km = KMeans(K, init="k-means++", n_init=1, random_state=key).fit(F[rest])     # eq 7
            D = np.linalg.norm(F[rest][:, None] - km.cluster_centers_[None], axis=2)      # eq 9
            pick = []
            for k in range(K):  # eq 10; a row is masked once taken so each centroid gets its own image
                pick.append(int(np.argmin(D[:, k])))
                D[pick[-1]] = np.inf
            idx = rest[pick]
        else:
            idx = rest[np.argsort(-np.asarray(filesizes)[rest], kind="stable")[:K]]
        levels.append(idx[np.lexsort((idx, delta[idx]))])  # eq 14: ascending delta, ties by filename
        rest = np.setdiff1d(rest, idx)
        times.append(time.perf_counter() - t0)  # cumulative, like Table XXI
    return levels, times


def text_to_bits(s):
    return "".join(f"{b:08b}" for b in s.encode("utf-8"))


def bits_to_text(bits):
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits) - 7, 8)).decode("utf-8", "replace")


def hide(bits, L):
    """Alg. 1 with the hierarchical CID selection principle. L[u] = log2 K_u bits per image of level u (eq 13).
    A value already sent in this message moves to the next level, which reads its own L[u] bits; the receiver
    knows the level from the retrieved image. Last image carries the number of padding zeros.
    Returns [(level, value)], number of forced repeats (all levels used up)."""
    used, out, pos, repeats = set(), [], 0, 0

    def take(fits):
        nonlocal repeats
        for u in range(len(L)):
            v = fits(u)
            if v is not None and (u, v) not in used:
                break
        else:
            u, v, repeats = 0, fits(0), repeats + 1
        used.add((u, v))
        out.append((u, v))
        return u

    while pos < len(bits):
        pos += L[take(lambda u: int(bits[pos:pos + L[u]].ljust(L[u], "0"), 2))]
    pad = pos - len(bits)
    take(lambda u: pad if pad < 2 ** L[u] else None)
    return out, repeats


def unhide(pairs, L):  # Alg. 2 lines 8-9
    bits = "".join(f"{v:0{L[u]}b}" for u, v in pairs[:-1])
    return bits[:max(0, len(bits) - pairs[-1][1])]


def features(paths, size, cache_file):
    """SIFT of every dataset image at W x H, cached (descriptors are whole numbers 0..255, stored as uint8)."""
    names = np.array([os.path.basename(p) for p in paths])
    if os.path.exists(cache_file):
        z = np.load(cache_file)
        if np.array_equal(z["names"], names):
            o = z["offs"]
            return ([z["pts"][a:b] for a, b in zip(o, o[1:])],
                    [z["desc"][a:b].astype(np.float32) for a, b in zip(o, o[1:])])
    pts, desc = [], []
    for i, p in enumerate(paths):
        a, b = sift(prep(imread(p), size))
        pts.append(a)
        desc.append(b)
        if (i + 1) % 100 == 0:
            print(f"  SIFT {i + 1}/{len(paths)}")
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    np.savez(cache_file, names=names, offs=np.cumsum([0] + [len(d) for d in desc]),
             pts=np.concatenate(pts), desc=np.concatenate(desc).astype(np.uint8))
    return pts, desc


class Retriever:
    """Second SIFT at the receiver: Lowe ratio test (eq 17) + RANSAC homography (eq 18), pick max inliers J (eq 19)."""

    def __init__(self, ids, pts, desc, F, T=0.7):
        self.ids, self.pts, self.desc, self.F, self.T = np.asarray(ids), pts, desc, F, T
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        self.flann.add(desc)
        self.flann.train()
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def query(self, img):
        return self.query_feats(*sift(img))

    def query_feats(self, qp, qd):
        """-> (dataset image id, J, (query pts, image pts) of the RANSAC inliers or None)"""
        if len(qd) < 2:
            return int(self.ids[0]), 0, None
        # shortcut: only the top SHORTLIST images by nearest-neighbour votes get the full Lowe + RANSAC score, and the
        # first with STOP_J inliers wins; scoring every CID image is the paper-exact (and much slower) version.
        votes = np.bincount([m.imgIdx for m in self.flann.match(qd)], minlength=len(self.ids))
        cands = np.argsort(-votes, kind="stable")[:SHORTLIST]
        best = (int(cands[0]), 0, None)
        for c in cands:
            good = [p[0] for p in self.bf.knnMatch(qd, self.desc[c], k=2)
                    if len(p) == 2 and p[0].distance < self.T * p[1].distance]
            if len(good) < MIN_MATCH:
                continue
            src = qp[[m.queryIdx for m in good]]
            dst = self.pts[c][[m.trainIdx for m in good]]
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is not None and mask.sum() > best[1]:
                keep = mask.ravel() == 1
                best = (int(c), int(mask.sum()), (src[keep], dst[keep]))
                if best[1] >= STOP_J:
                    break
        return int(self.ids[best[0]]), best[1], best[2]

    def nearest_mean(self, qd):  # 'No-retrieval' ablation, eq 22
        return int(self.ids[np.argmin(np.linalg.norm(self.F - mean_desc(qd)[1], axis=1))])


class CIS:
    """Sender and receiver share the public image folder plus (size, key); both rebuild the same CID."""

    def __init__(self, image_dir, size=512, key=0, T=0.7, method="sift"):
        self.paths, self.size, self.T = list_images(image_dir), size, T
        if len(self.paths) < 8:
            raise ValueError(f"need at least 8 images in {image_dir}")
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache",
                             f"{os.path.basename(os.path.normpath(image_dir))}_{size}.npz")
        self.pts, self.desc = features(self.paths, size, cache)
        raw, self.F = map(np.stack, zip(*(mean_desc(d) for d in self.desc)))
        # eq 14 says delta = max(d~), but eq 6 makes that 1 for every image; the raw mean descriptor's max is used
        self.delta = raw.max(1)
        sizes = [os.path.getsize(p) for p in self.paths] if method == "filesize" else None
        self.levels, self.build_times = build_cid(self.F, self.delta, level_sizes(len(self.paths)), key, sizes)
        self.L = [len(lv).bit_length() - 1 for lv in self.levels]
        self.where = {int(i): (u, v) for u, lv in enumerate(self.levels) for v, i in enumerate(lv)}
        self._retriever = None

    def retriever(self, ids=None):
        ids = np.concatenate(self.levels) if ids is None else np.asarray(ids)
        return Retriever(ids, [self.pts[i] for i in ids], [self.desc[i] for i in ids], self.F[ids], self.T)

    def hide(self, text):
        """-> dataset image ids to send in order, [(level, value)], forced repeats. The message's CRC-16 follows it."""
        crc = binascii.crc_hqx(text.encode("utf-8"), 0)
        pairs, repeats = hide(text_to_bits(text) + f"{crc:0{CRC_BITS}b}", self.L)
        return [int(self.levels[u][v]) for u, v in pairs], pairs, repeats

    def decode(self, ids):
        """received image ids -> message, or None unless hide(message) sends exactly these ids (CRC and levels agree)"""
        text = bits_to_text(unhide([self.where[g] for g in ids], self.L)[:-CRC_BITS])
        return text if self.hide(text)[0] == ids else None

    def extract(self, imgs):
        """imgs: received (possibly attacked) BGR images in order -> text, [(image id, J, inliers)] as retrieved,
        status: 'verified', 'repaired' (one wrong photo replaced so the message checks out) or 'corrupt'"""
        self._retriever = self._retriever or self.retriever()
        found = [self._retriever.query(prep(im, self.size)) for im in imgs]
        ids = [g for g, _, _ in found]
        if (text := self.decode(ids)) is not None:
            return text, found, "verified"
        # shortcut: repairs one wrong photo, and only among the REPAIR least-confident ones; 2+ would need pairs of tries
        for p in sorted(range(len(ids)), key=lambda i: found[i][1])[:REPAIR]:
            for g in self.where:  # an attack can blank a photo completely, so every CID image is a candidate
                if g != ids[p] and (text := self.decode(ids[:p] + [g] + ids[p + 1:])) is not None:
                    return text, found, "repaired"
        return bits_to_text(unhide([self.where[g] for g in ids], self.L)[:-CRC_BITS]), found, "corrupt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/voc500")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--key", type=int, default=0, help="shared secret: K-Means++ seed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    h = sub.add_parser("hide")
    h.add_argument("text")
    h.add_argument("--out", default="stego")
    e = sub.add_parser("extract")
    e.add_argument("folder")
    a = ap.parse_args()

    cis = CIS(a.images, a.size, a.key)
    if a.cmd == "build":
        print("level sizes:", [len(lv) for lv in cis.levels], "bits per image:", cis.L)
        print("cumulative build time (s):", [round(t, 3) for t in cis.build_times])
    elif a.cmd == "hide":
        ids, _, repeats = cis.hide(a.text)
        os.makedirs(a.out, exist_ok=True)
        for i, g in enumerate(ids):  # the original files, byte for byte
            shutil.copyfile(cis.paths[g], os.path.join(a.out, f"{i:03d}{os.path.splitext(cis.paths[g])[1]}"))
        print(f"{len(ids)} stego images in {a.out} ({repeats} forced repeats)")
    else:
        text, _, status = cis.extract([imread(p) for p in list_images(a.folder)])
        print(text)
        print(f"({status})")

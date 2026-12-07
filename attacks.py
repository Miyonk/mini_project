"""Channel attacks. Every function maps a BGR uint8 image to a BGR uint8 image.

White-box: the exact parameters of the paper's Table V / Table X (PASCAL VOC2012) and Table XV.
Black-box: the paper used the Meitu Xiuxiu GUI app, WeChat and Weibo, which cannot be scripted, so those are
OpenCV approximations of each named effect (Table VI, XVI, XVII). Real black-box tests go through the demo app.
"""
from functools import reduce
import hashlib
import inspect
import cv2
import numpy as np

_rng = np.random.default_rng(0)


def derive_seed(image_id, attack_name: str, trial: int = 0) -> int:
    """Derive a cross-process deterministic integer seed from (image_id, attack_name, trial)."""
    h = hashlib.blake2b(f"{image_id}:{attack_name}:{trial}".encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "little")


def _call_attack(fn, img, rng: np.random.Generator | None = None):
    if rng is None:
        return fn(img)
    try:
        sig = inspect.signature(fn)
        if "rng" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return fn(img, rng=rng)
    except (TypeError, ValueError):
        pass
    return fn(img)


def chain(*fs):
    def f(img, rng: np.random.Generator | None = None):
        return reduce(lambda x, fn: _call_attack(fn, x, rng=rng), fs, img)
    return f


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ---------- white-box, geometric (Fig. 2b-e) ----------
def center_crop(r):  # black centered rectangle covering a fraction r of the area
    def f(img, rng: np.random.Generator | None = None):
        h, w = img.shape[:2]
        ch, cw = int(h * r ** .5), int(w * r ** .5)
        out = img.copy()
        out[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2] = 0
        return out
    return f


def edge_crop(r):  # black border band covering a fraction r of the area
    def f(img, rng: np.random.Generator | None = None):
        h, w = img.shape[:2]
        ih, iw = int(h * (1 - r) ** .5), int(w * (1 - r) ** .5)
        y, x = (h - ih) // 2, (w - iw) // 2
        out = np.zeros_like(img)
        out[y:y + ih, x:x + iw] = img[y:y + ih, x:x + iw]
        return out
    return f


def rotate(deg):  # counter-clockwise, same canvas, black corners
    def f(img, rng: np.random.Generator | None = None):
        h, w = img.shape[:2]
        return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0), (w, h))
    return f


def translate(dx, dy):
    def f(img, rng: np.random.Generator | None = None):
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), img.shape[1::-1])
    return f


# ---------- white-box, non-geometric (Fig. 2f-o) ----------
def jpeg(q):
    def f(img, rng: np.random.Generator | None = None):
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return f


def gauss_noise(var):  # variance on the [0, 1] intensity scale (imnoise / skimage convention)
    def f(img, rng: np.random.Generator | None = None):
        gen = _rng if rng is None else rng
        return _u8(img + gen.normal(0, var ** .5 * 255, img.shape))
    return f


def salt_pepper(density):
    def f(img, rng: np.random.Generator | None = None):
        gen = _rng if rng is None else rng
        out, m = img.copy(), gen.random(img.shape[:2])
        out[m < density / 2], out[m > 1 - density / 2] = 0, 255
        return out
    return f


def speckle(var):
    def f(img, rng: np.random.Generator | None = None):
        gen = _rng if rng is None else rng
        return _u8(img * (1 + gen.normal(0, var ** .5, img.shape)))
    return f


def scale(r):
    def f(img, rng: np.random.Generator | None = None):
        return cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_CUBIC)
    return f


def gamma(g):
    lut = _u8((np.arange(256) / 255) ** g * 255)
    def f(img, rng: np.random.Generator | None = None):
        return cv2.LUT(img, lut)
    return f


def che(img, rng: np.random.Generator | None = None):  # color histogram equalization, per channel
    return cv2.merge([cv2.equalizeHist(c) for c in cv2.split(img)])


def median(img, rng: np.random.Generator | None = None):
    return cv2.medianBlur(img, 3)


def mean(img, rng: np.random.Generator | None = None):
    return cv2.blur(img, (3, 3))


def gauss_filter(img, rng: np.random.Generator | None = None):
    return cv2.GaussianBlur(img, (3, 3), 0)


# ---------- black-box approximations (Fig. 3) ----------
def _dodge(img):  # classic pencil sketch: gray "color-dodged" by its blurred negative
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.divide(g, 255 - cv2.GaussianBlur(255 - g, (21, 21), 0), scale=256)


def sketch(img, rng: np.random.Generator | None = None):
    return cv2.cvtColor(_dodge(img), cv2.COLOR_GRAY2BGR)


def crayon(img, rng: np.random.Generator | None = None):  # pencil lines over washed-out pastel colour
    return _u8((255 - (255 - img.astype(np.float32)) * .5) * _dodge(img)[..., None] / 255)


def full_color(img, rng: np.random.Generator | None = None):  # strong hue rotation + saturation boost
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[..., 0] = (hsv[..., 0] + 60) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.8 + 40, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _text(img, x, y, color, s):
    cv2.putText(img, "Steganography", (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, max(1, int(2 * s)), cv2.LINE_AA)


def watermark(corner):  # single-line text watermark in one corner
    def f(img, rng: np.random.Generator | None = None):
        h, w = img.shape[:2]
        s = w / 900
        (tw, th), _ = cv2.getTextSize("Steganography", cv2.FONT_HERSHEY_SIMPLEX, s, max(1, int(2 * s)))
        x = 8 if "left" in corner else w - tw - 8
        y = th + 8 if "top" in corner else h - 8
        out = img.copy()
        _text(out, x, y, (235, 235, 235), s)
        return out
    return f


def tiled(color):  # text repeated over the whole image, semi-transparent
    def f(img, rng: np.random.Generator | None = None):
        h, w = img.shape[:2]
        s, over = w / 700, img.copy()
        for i, y in enumerate(range(20, h, int(40 * s) + 10)):
            for x in range(-(i % 2) * int(120 * s), w, int(260 * s)):
                _text(over, x, y, color, s)
        return cv2.addWeighted(over, 0.5, img, 0.5, 0)
    return f


def stamp_border(img, rng: np.random.Generator | None = None):  # shrink onto white paper with a perforated stamp edge
    h, w = img.shape[:2]
    out = np.full_like(img, 255)
    m = int(0.07 * min(h, w))
    out[m:h - m, m:w - m] = cv2.resize(img, (w - 2 * m, h - 2 * m), interpolation=cv2.INTER_AREA)
    r = max(2, m // 4)
    for x in range(0, w, 3 * r):
        cv2.circle(out, (x, 0), r, (60, 60, 60), -1)
        cv2.circle(out, (x, h - 1), r, (60, 60, 60), -1)
    for y in range(0, h, 3 * r):
        cv2.circle(out, (0, y), r, (60, 60, 60), -1)
        cv2.circle(out, (w - 1, y), r, (60, 60, 60), -1)
    return out


def folded_border(img, rng: np.random.Generator | None = None):  # paper photo with a bent corner and a fold shadow on white
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[.06 * w, .05 * h], [.95 * w, .03 * h], [.92 * w, .95 * h], [.04 * w, .93 * h]])
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(255, 255, 255))
    shade = np.ones((1, w, 1), np.float32)
    shade[0, w // 2:] = np.linspace(0.8, 1.0, w - w // 2)[:, None]
    return _u8(out * shade)


def beautify(img, rng: np.random.Generator | None = None):  # skin smoothing + brighter, warmer, more saturated
    out = cv2.bilateralFilter(img, 9, 50, 50)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 1.15
    hsv[..., 2] = hsv[..., 2] * 1.05 + 12
    out = cv2.cvtColor(_u8(hsv), cv2.COLOR_HSV2BGR).astype(np.float32)
    return _u8(out * np.float32([0.97, 1.0, 1.05]))


def social(long_side, q):  # platform recompression: downscale to a max size, re-encode JPEG
    def f(img, rng: np.random.Generator | None = None):
        k = long_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        return jpeg(q)(img, rng=rng)
    return f


# ---------- suites: name -> fn, in the paper's table order ----------
WHITE = {  # Table X, PASCAL VOC2012 parameters
    "Center cropping 5%": center_crop(.05), "Center cropping 10%": center_crop(.10),
    "Center cropping 20%": center_crop(.20),
    "Edge cropping 5%": edge_crop(.05), "Edge cropping 10%": edge_crop(.10), "Edge cropping 20%": edge_crop(.20),
    "Rotation 10°": rotate(10), "Rotation 30°": rotate(30), "Rotation 50°": rotate(50),
    "Translation (36,20)": translate(36, 20), "Translation (40,25)": translate(40, 25),
    "JPEG Q90": jpeg(90), "Gauss noise σ0.001": gauss_noise(.001), "Salt & pepper 0.001": salt_pepper(.001),
    "Speckle noise σ0.01": speckle(.01), "Median filter 3×3": median, "Mean filter 3×3": mean,
    "Gauss filter 3×3": gauss_filter, "Scaling 3.0": scale(3.0), "C-H-E": che, "Gamma 0.8": gamma(.8),
}
GEOMETRIC = list(WHITE)[:11]

BLACK = {  # Table VI (simulated)
    "Crayon": crayon, "Sketch": sketch, "Full color": full_color,
    "Watermark top left": watermark("top left"), "Watermark top right": watermark("top right"),
    "Watermark bottom left": watermark("bottom left"), "Watermark bottom right": watermark("bottom right"),
    "Tiled watermark light": tiled((255, 255, 255)), "Tiled watermark dark": tiled((30, 30, 30)),
    "Stamp border": stamp_border, "Folded border": folded_border, "Beautification": beautify,
}

MIXED = {  # Table XV
    "Gauss noise σ0.01": gauss_noise(.01), "Salt & pepper 0.01": salt_pepper(.01),
    "Speckle noise σ0.05": speckle(.05),
    "Gauss + S&P 0.001": chain(gauss_noise(.001), salt_pepper(.001)),
    "Gauss + S&P + Speckle 0.001": chain(gauss_noise(.001), salt_pepper(.001), speckle(.001)),
    "Gauss + Median 3×3": chain(gauss_noise(.001), median),
    "Gauss + Median + Mean 3×3": chain(gauss_noise(.001), median, mean),
    "S&P + Translation (36,20)": chain(salt_pepper(.001), translate(36, 20)),
    "S&P + Rotation 30°": chain(salt_pepper(.001), rotate(30)),
    "S&P + Center cropping 5%": chain(salt_pepper(.001), center_crop(.05)),
    "S&P + Edge cropping 5%": chain(salt_pepper(.001), edge_crop(.05)),
    "Rotation 30° + C-H-E": chain(rotate(30), che),
    "Edge + Center cropping 5%": chain(edge_crop(.05), center_crop(.05)),
}

HYBRID = {  # Table XVI: white-box + black-box
    f"{a} + {b}": chain(fa, fb)
    for a, fa in [("Edge cropping 5%", edge_crop(.05)), ("Rotation 30°", rotate(30)),
                  ("S&P 0.001", salt_pepper(.001)), ("Median 3×3", median)]
    for b, fb in [("sketch", sketch), ("tiled watermark", tiled((255, 255, 255))), ("stamp border", stamp_border)]
}

SOCIAL = {"WeChat (simulated)": social(1080, 75), "Weibo (simulated)": social(690, 80)}  # Table XVII

SUITES = {"white": WHITE, "black": BLACK, "mixed": MIXED, "hybrid": HYBRID, "social": SOCIAL}
ATTACKS = {**WHITE, **BLACK, **MIXED, **HYBRID, **SOCIAL}


def apply_attack(
    img,
    attack_name: str,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    image_id: int | str | None = None,
    trial: int = 0,
):
    """Apply a named attack deterministically when seed or image_id is provided."""
    if attack_name not in ATTACKS:
        raise KeyError(f"Unknown attack: {attack_name}")
    if rng is None:
        if seed is not None:
            rng = np.random.default_rng(seed)
        elif image_id is not None:
            rng = np.random.default_rng(derive_seed(image_id, attack_name, trial))
    return ATTACKS[attack_name](img, rng=rng)

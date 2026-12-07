"""Build the shareable static demo in site/: python export_site.py
Thumbnails of every image (for in-browser Hide) and real extraction results for every attack on one sample message."""
import json, os, shutil, sys
import cv2
import numpy as np
from attacks import SUITES
from cis import CIS, imread

SAMPLE, W, H, COLS = "meet at dawn", 160, 120, 20
OUT = "site"


def cell(img):  # fit inside W x H on film black, like a contact sheet frame
    s = min(W / img.shape[1], H / img.shape[0])
    r = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    c = np.full((H, W, 3), 17, np.uint8)
    y, x = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    c[y:y + r.shape[0], x:x + r.shape[1]] = r
    return c


def sprite(cells, cols, path):
    cells += [np.full((H, W, 3), 17, np.uint8)] * (-len(cells) % cols)
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tofile(path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cis = CIS("data/voc500")
    sprite([cell(imread(p)) for p in cis.paths], COLS, f"{OUT}/sprite.jpg")
    os.makedirs(f"{OUT}/photos", exist_ok=True)
    for i, p in enumerate(cis.paths):  # originals, byte for byte, for the page's download/upload check
        assert p.lower().endswith(".jpg"), f"the page expects .jpg photos: {p}"
        shutil.copyfile(p, f"{OUT}/photos/{i}.jpg")
    ids, _, _ = cis.hide(SAMPLE)
    stego = [imread(cis.paths[g]) for g in ids]
    attacks, cells = [], []
    for suite, table in SUITES.items():
        for name, f in table.items():
            got = [f(im) for im in stego]
            text, found, status = cis.extract(got)
            attacks.append(dict(name=name, suite=suite, text=text, status=status, found=[g for g, _, _ in found]))
            cells += [cell(im) for im in got]
            print(f"{len(attacks):2d} {'ok ' if text == SAMPLE else 'BAD'} {status:8} {name}", file=sys.stderr, flush=True)
    sprite(cells, len(ids), f"{OUT}/attacks.jpg")
    data = dict(n=len(cis.paths), L=cis.L, levels=[lv.tolist() for lv in cis.levels], cols=COLS, cell=[W, H],
                sample=dict(text=SAMPLE, ids=ids), attacks=attacks,
                # expected ids for the browser port of hide(), checked by test_site.js
                checks={t: cis.hide(t)[0] for t in ["", "a", "aaaa", "Meet at the north gate at 6 — aaaa      zzzz",
                                                     "x" * 300]})
    with open(f"{OUT}/data.json", "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    print("wrote", OUT, file=sys.stderr)

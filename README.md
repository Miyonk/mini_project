# Robust coverless image steganography

Reproduction of Meng et al., "Toward Resisting Black-Box Attacks: A Robust Coverless Image Steganography Based on
Hierarchical CID and Dual SIFT", IEEE TDSC 23(1), 2026. No pixel is modified: the message is which photos of a shared
public set are sent, and in what order. The receiver re-identifies each (possibly attacked) photo with SIFT + RANSAC.

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
python fetch_voc.py            # first 500 PASCAL VOC2012 images -> data/voc500
python test_cis.py             # self-checks
```

## Use

| Command | What it does |
|---|---|
| `python cis.py hide "meet at dawn" --out stego` | copy the photos that carry the message into `stego/` |
| `python cis.py extract stego` | recover the message from those photos |
| `python app.py` | local demo website (Hide / Extract with optional attack) at http://127.0.0.1:7860 |
| `python bench.py --images data/voc500` | paper's robustness experiments -> `results/` |
| `python export_site.py` then `node test_site.js` | static demo page in `site/` |

`cis.py` holds the method, `attacks.py` the 60 white-box, black-box, mixed, hybrid and social-media attacks
(black-box and social ones are OpenCV simulations of the paper's app/WeChat/Weibo effects).

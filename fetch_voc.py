"""Stream the PASCAL VOC2012 trainval tar and keep the first N JPEGs (no 2 GB download)."""
import argparse, os, tarfile, urllib.request

URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--out", default="data/voc500")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

got = 0
with urllib.request.urlopen(URL, timeout=60) as r, tarfile.open(fileobj=r, mode="r|") as t:
    for m in t:  # JPEGImages start after ~17k small XML annotations (~30 MB in)
        if m.isfile() and "/JPEGImages/" in m.name:
            with open(os.path.join(a.out, os.path.basename(m.name)), "wb") as f:
                f.write(t.extractfile(m).read())
            got += 1
            if got % 50 == 0:
                print(f"{got}/{a.n}")
            if got == a.n:
                break
print(f"saved {got} images to {a.out}")

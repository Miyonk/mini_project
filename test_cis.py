"""Self-checks: python test_cis.py  (needs data/voc500 for the image round trips)"""
import random
import cv2
from cis import CIS, hide, unhide, imread, level_sizes
from attacks import chain, jpeg, rotate
from bench import capacity, p_repeat, utilization

# eqs 8/11/12 and the paper's worked example (Sec. III-B)
assert level_sizes(500) == [256, 128, 64, 32, 16, 4]
assert level_sizes(512) == [256, 256]
# eq 3: l=8, n=100 -> 99.999999983%
assert abs(p_repeat(8, 100) - 0.99999999983) < 1e-11 and p_repeat(8, 257) == 1.0
# Table IV (eq 20): PASCAL l_max=13, COCO l_max=16
assert [capacity(8 * b, 13) for b in (1, 10, 100, 1024)] == [2, 8, 63, 632]
assert [capacity(8 * b, 16) for b in (1, 10, 100, 1024)] == [2, 6, 51, 513]
# Fig. 6: DCMH-CNN keeps only K1 images; the hierarchy keeps (almost) all
assert round(100 * 2 ** 13 / 11540, 1) == 71.0 and round(100 * 2 ** 16 / 82783, 1) == 79.2
assert utilization(11540) == 1.0 and utilization(82783) > 0.9999

# hide/unhide on random bitstreams, incl. forced repeats when every level is used up
L = [8, 7, 6, 5, 4, 2]
rnd = random.Random(0)
for n in [0, 1, 7, 8, 9, 50, 2000]:
    bits = "".join(rnd.choice("01") for _ in range(n))
    pairs, repeats = hide(bits, L)
    assert unhide(pairs, L) == bits, n
    assert all(v < 2 ** L[u] for u, v in pairs)
    assert repeats > 0 or len(set(pairs)) == len(pairs)

# real images: repeated bytes must not repeat images; survives JPEG + rotation
cis = CIS("data/voc500")
msg = "Meet at the north gate at 6 — aaaa      zzzz"
ids, _, repeats = cis.hide(msg)
assert repeats == 0 and len(set(ids)) == len(ids)
stego = [imread(cis.paths[g]) for g in ids]
text, _, status = cis.extract(stego)
assert (text, status) == (msg, "verified")
attack = chain(jpeg(90), rotate(10))
assert cis.extract([attack(im) for im in stego])[0] == msg
# one photo destroyed (all black): the checksum catches it and the receiver repairs it
stego[5] = stego[5] * 0
text, _, status = cis.extract(stego)
assert (text, status) == (msg, "repaired"), (text, status)
assert cis.decode(ids[:5] + [ids[0]] + ids[6:]) is None  # a wrong photo is never passed off as the message
print("all checks passed")

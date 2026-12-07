"""Synchronization-safe, erasure-aware channel coding for coverless image steganography.

Eliminates variable-width bit-slip from Meng et al.'s greedy hide()/unhide() by:
1. Framing payloads with a fixed 2-byte length header + 4-byte CRC-32 integrity check.
2. Encoding with Reed-Solomon parity over GF(2^8) (reedsolo.RSCodec).
3. Whitening codeword bytes with a keyed BLAKE2b stream so repeated payloads
   (e.g. "aaaaaaaaaaaa") distribute uniformly across symbol buckets without collisions.
4. Mapping each byte deterministically to a fixed-width pair of 4-bit nibbles
   (2 images per byte) across all CID levels with L[u] >= 4.
   Any image whose retriever flags is_erasure=True marks its corresponding RS byte
   in erase_pos, exploiting RS's 2x erasure-correction capacity (2*t + e <= nsym).
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from typing import Any

import numpy as np
from reedsolo import RSCodec, ReedSolomonError


def _keystream(key: int, nbytes: int, domain: str = "rs_whiten") -> bytes:
    """Deterministic pseudorandom byte stream derived from the shared key."""
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        digest = hashlib.blake2b(
            f"{domain}:{key}:{counter}".encode("utf-8"),
            digest_size=64,
        ).digest()
        out.extend(digest)
        counter += 1
    return bytes(out[:nbytes])


class RSErasureCodec:
    """Fixed-width, CRC-verified, erasure-aware Reed-Solomon codec over CID levels."""

    def __init__(
        self,
        levels: list[np.ndarray],
        parity_frac: float = 0.30,
        min_nsym: int = 6,
        key: int = 0,
        symbol_bits: int = 4,
    ) -> None:
        if symbol_bits != 4:
            raise ValueError("RSErasureCodec currently requires symbol_bits=4 (byte-aligned 2 images/byte)")
        self.levels = [np.asarray(lv, dtype=np.int64) for lv in levels]
        self.L = [len(lv).bit_length() - 1 for lv in self.levels]
        self.parity_frac = float(parity_frac)
        self.min_nsym = int(min_nsym)
        self.key = int(key)
        self.symbol_bits = symbol_bits

        # Build mapping for all levels with L[u] >= symbol_bits (CID1..CID5 for VOC500)
        self.usable_levels = [u for u, l_u in enumerate(self.L) if l_u >= symbol_bits]
        self.buckets: list[list[int]] = [[] for _ in range(1 << symbol_bits)]
        self.id_to_sym: dict[int, int] = {}
        mask = (1 << symbol_bits) - 1
        for u in self.usable_levels:
            for v, img_id in enumerate(self.levels[u]):
                gid = int(img_id)
                sym = v & mask
                self.buckets[sym].append(gid)
                self.id_to_sym[gid] = sym

        self.max_images = sum(len(b) for b in self.buckets)

    def _choose_nsym(self, data_len: int) -> int:
        nsym = max(self.min_nsym, math.ceil(data_len * self.parity_frac))
        if nsym % 2 == 1:
            nsym += 1
        return min(nsym, 254 - data_len)

    def encode(self, payload: bytes) -> tuple[list[int], dict[str, Any]]:
        """Encode raw payload bytes -> ordered list of unique dataset image IDs + framing metadata."""
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        payload_b = bytes(payload)
        crc = zlib.crc32(payload_b) & 0xFFFFFFFF
        frame = struct.pack(">H", len(payload_b)) + payload_b + struct.pack(">I", crc)

        if len(frame) > 240:
            raise ValueError(f"Single-block RS payload too large ({len(frame)} bytes); max 240 framed bytes")

        nsym = self._choose_nsym(len(frame))
        if nsym < 2:
            raise ValueError(f"Insufficient RS parity headroom for frame length {len(frame)}")

        rsc = RSCodec(nsym)
        codeword = bytes(rsc.encode(frame))
        ks = _keystream(self.key, len(codeword))
        whitened = bytes(a ^ b for a, b in zip(codeword, ks))

        # Split each whitened byte into (hi_nibble, lo_nibble) -> 2 distinct images per byte
        nibbles: list[int] = []
        for byte_val in whitened:
            nibbles.append((byte_val >> 4) & 0xF)
            nibbles.append(byte_val & 0xF)

        if len(nibbles) > self.max_images:
            raise ValueError(f"Need {len(nibbles)} images, but pool only has {self.max_images} usable slots")

        used_per_bucket = [0] * 16
        image_ids: list[int] = []
        for sym in nibbles:
            idx = used_per_bucket[sym]
            if idx >= len(self.buckets[sym]):
                raise RuntimeError(
                    f"Symbol bucket {sym} exhausted ({idx}/{len(self.buckets[sym])} used); "
                    f"increase pool size or reduce payload length"
                )
            image_ids.append(self.buckets[sym][idx])
            used_per_bucket[sym] += 1

        meta = {
            "nsym": nsym,
            "codeword_len": len(codeword),
            "frame_len": len(frame),
            "num_images": len(image_ids),
        }
        return image_ids, meta

    def decode(
        self,
        rx_ids: list[int],
        erasure_flags: list[bool],
        meta: dict[str, Any],
        confidences: list[float] | None = None,
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Decode received image IDs + erasure flags -> original payload bytes or None on failure."""
        expected_imgs = int(meta["num_images"])
        nsym = int(meta["nsym"])
        codeword_len = int(meta["codeword_len"])

        if len(rx_ids) != expected_imgs or len(erasure_flags) != expected_imgs:
            raise ValueError(
                f"Expected {expected_imgs} images/flags, got {len(rx_ids)} ids and {len(erasure_flags)} flags"
            )
        if confidences is not None and len(confidences) != expected_imgs:
            raise ValueError(
                f"Expected {expected_imgs} confidences, got {len(confidences)}"
            )

        # Reassemble 4-bit nibbles into whitened bytes and track byte-level erasures
        rx_nibbles: list[int] = []
        effective_img_erasures: list[bool] = []
        img_confs: list[float] = []
        for idx, (gid, is_erased) in enumerate(zip(rx_ids, erasure_flags)):
            sym = self.id_to_sym.get(int(gid))
            if sym is None:
                # Out-of-band CID level (e.g. CID6) cannot carry a 4-bit symbol -> automatic erasure
                rx_nibbles.append(0)
                effective_img_erasures.append(True)
                img_confs.append(-1e9)
            else:
                rx_nibbles.append(sym)
                effective_img_erasures.append(bool(is_erased))
                img_confs.append(float(confidences[idx]) if confidences is not None else 0.0)

        whitened = bytearray(codeword_len)
        erase_pos: list[int] = []
        byte_conf_map: dict[int, float] = {}
        for byte_idx in range(codeword_len):
            hi_idx = 2 * byte_idx
            lo_idx = hi_idx + 1
            whitened[byte_idx] = ((rx_nibbles[hi_idx] & 0xF) << 4) | (rx_nibbles[lo_idx] & 0xF)
            if effective_img_erasures[hi_idx] or effective_img_erasures[lo_idx]:
                erase_pos.append(byte_idx)
                byte_conf_map[byte_idx] = min(img_confs[hi_idx], img_confs[lo_idx])

        ks = _keystream(self.key, codeword_len)
        rx_codeword = bytearray(a ^ b for a, b in zip(whitened, ks))

        raw_byte_erasures = len(erase_pos)
        if len(erase_pos) > nsym:
            # Keep the nsym lowest-confidence erased bytes; let RS + length + CRC-32 validate or reject.
            ranked = sorted(erase_pos, key=lambda b: (byte_conf_map[b], b))
            erase_pos = sorted(ranked[:nsym])

        info: dict[str, Any] = {
            "nsym": nsym,
            "num_image_erasures": sum(effective_img_erasures),
            "raw_byte_erasures": raw_byte_erasures,
            "num_byte_erasures": len(erase_pos),
            "rs_ok": False,
            "crc_ok": False,
        }

        rsc = RSCodec(nsym)
        try:
            decoded_msg, _, _ = rsc.decode(rx_codeword, erase_pos=erase_pos)
            frame = bytes(decoded_msg)
            info["rs_ok"] = True
        except ReedSolomonError:
            return None, info

        if len(frame) < 6:
            return None, info
        (payload_len,) = struct.unpack(">H", frame[:2])
        if 2 + payload_len + 4 != len(frame):
            return None, info

        payload = frame[2 : 2 + payload_len]
        (expected_crc,) = struct.unpack(">I", frame[2 + payload_len :])
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            return None, info

        info["crc_ok"] = True
        return payload, info

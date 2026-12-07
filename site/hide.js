// CRC-16/XMODEM, the same as Python's binascii.crc_hqx(data, 0): hidden after the message so the receiver can verify it
const crc16 = bytes => bytes.reduce((c, b) => {
  c ^= b << 8;
  for (let k = 0; k < 8; k++) c = c & 0x8000 ? (c << 1 ^ 0x1021) & 0xffff : c << 1 & 0xffff;
  return c;
}, 0);
// Port of CIS.hide(): message (+ its CRC-16) -> [(level, value)] -> dataset image ids. Checked against Python by test_site.js.
function hideIds(text, L, levels) {
  const msg = new TextEncoder().encode(text);
  const bits = [...msg].map(b => b.toString(2).padStart(8, '0')).join('') + crc16(msg).toString(2).padStart(16, '0');
  const used = new Set(), pairs = [];
  let pos = 0, repeats = 0;
  const take = fits => {
    let u, v;
    for (u = 0; u < L.length; u++) { v = fits(u); if (v !== null && !used.has(u + ',' + v)) break; }
    if (u === L.length) { u = 0; v = fits(0); repeats++; }  // every level used up: forced repeat
    used.add(u + ',' + v); pairs.push([u, v]);
    return u;
  };
  while (pos < bits.length) pos += L[take(u => parseInt(bits.slice(pos, pos + L[u]).padEnd(L[u], '0'), 2))];
  const pad = pos - bits.length;
  take(u => pad < 2 ** L[u] ? pad : null);
  return { bits, pairs, ids: pairs.map(([u, v]) => levels[u][v]), repeats, pad };
}
// Port of CIS.decode(): received dataset image ids, in order -> message, or null unless hiding that message
// sends exactly these ids (so the CRC and every level choice agree)
function unhideIds(ids, L, levels) {
  const where = new Map();
  levels.forEach((lv, u) => lv.forEach((id, v) => where.set(id, [u, v])));
  const pairs = ids.map(id => where.get(id));
  if (!pairs.length || pairs.includes(undefined)) return null;
  let bits = pairs.slice(0, -1).map(([u, v]) => v.toString(2).padStart(L[u], '0')).join('');
  bits = bits.slice(0, Math.max(0, bits.length - pairs[pairs.length - 1][1])).slice(0, -16);
  const text = new TextDecoder().decode(new Uint8Array((bits.match(/.{8}/g) || []).map(b => parseInt(b, 2))));
  const again = hideIds(text, L, levels).ids;
  return again.length === ids.length && again.every((g, i) => g === ids[i]) ? text : null;
}
// Port of the repair in CIS.extract(): try every photo of the set at the given (least-sure) positions
// until the message checks out -> { text, pos, id } or null
function repairIds(ids, order, L, levels) {
  for (const p of order) for (const lv of levels) for (const g of lv) {
    if (g === ids[p]) continue;
    const text = unhideIds(ids.map((x, i) => i === p ? g : x), L, levels);
    if (text !== null) return { text, pos: p, id: g };
  }
  return null;
}
if (typeof module !== 'undefined') module.exports = { crc16, hideIds, unhideIds, repairIds };

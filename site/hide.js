// Port of cis.hide(): message -> [(level, value)] -> dataset image ids. Checked against Python by test_site.js.
function hideIds(text, L, levels) {
  const bits = [...new TextEncoder().encode(text)].map(b => b.toString(2).padStart(8, '0')).join('');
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
// Port of cis.unhide(): received dataset image ids, in order -> message
function unhideIds(ids, L, levels) {
  const where = new Map();
  levels.forEach((lv, u) => lv.forEach((id, v) => where.set(id, [u, v])));
  const pairs = ids.map(id => where.get(id));
  if (!pairs.length || pairs.includes(undefined)) return null;
  let bits = pairs.slice(0, -1).map(([u, v]) => v.toString(2).padStart(L[u], '0')).join('');
  bits = bits.slice(0, Math.max(0, bits.length - pairs[pairs.length - 1][1]));
  return new TextDecoder().decode(new Uint8Array((bits.match(/.{8}/g) || []).map(b => parseInt(b, 2))));
}
if (typeof module !== 'undefined') module.exports = { hideIds, unhideIds };

// node test_site.js  (after python export_site.py): browser hide() must pick the same images as Python
const assert = require('assert'), { crc16, hideIds, unhideIds, repairIds } = require('./site/hide.js'), d = require('./site/data.json');
assert.strictEqual(crc16(new TextEncoder().encode('123456789')), 0x31c3);  // CRC-16/XMODEM check value, = Python crc_hqx
for (const [t, ids] of Object.entries(d.checks)) {
  assert.deepStrictEqual(hideIds(t, d.L, d.levels).ids, ids, t);
  assert.strictEqual(unhideIds(ids, d.L, d.levels), t, t);  // round trip
}
assert.deepStrictEqual(hideIds(d.sample.text, d.L, d.levels).ids, d.sample.ids);
// one wrong photo: the checksum catches it and the repair puts the right one back
const bad = d.sample.ids.map((g, i) => i === 3 ? d.sample.ids[0] : g);
assert.strictEqual(unhideIds(bad, d.L, d.levels), null);
assert.deepStrictEqual(repairIds(bad, [3], d.L, d.levels), { text: d.sample.text, pos: 3, id: d.sample.ids[3] });
console.log('site hide(), unhide() and repair match python');

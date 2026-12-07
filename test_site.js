// node test_site.js  (after python export_site.py): browser hide() must pick the same images as Python
const assert = require('assert'), { hideIds, unhideIds } = require('./site/hide.js'), d = require('./site/data.json');
for (const [t, ids] of Object.entries(d.checks)) {
  assert.deepStrictEqual(hideIds(t, d.L, d.levels).ids, ids, t);
  assert.strictEqual(unhideIds(ids, d.L, d.levels), t, t);  // round trip
}
assert.deepStrictEqual(hideIds(d.sample.text, d.L, d.levels).ids, d.sample.ids);
console.log('site hide() and unhide() match python');

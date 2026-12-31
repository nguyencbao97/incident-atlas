'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const buildAtlas = require('../docs/engine.js');

const dir = path.resolve(process.env.ATLAS_ARTIFACTS || path.join(__dirname, '../docs'));
require(path.join(dir, 'model.js'));
require('../docs/examples.js');
const parity = require(path.join(dir, 'parity.json'));
const { model, cases } = globalThis.ATLAS;
const scenarios = globalThis.SCENARIOS;
const { evaluate } = buildAtlas({ model, cases });

function close(actual, expected, where) {
  assert.ok(Math.abs(actual - expected) <= 1e-6, where + ' expected ' + expected + ', got ' + actual);
}

test('feature and weight dimensions agree with the five routing queues', () => {
  assert.deepEqual(model.labels, ['Identity', 'Messaging', 'Endpoint', 'Collaboration', 'Network']);
  assert.equal(new Set(model.terms).size, model.terms.length);
  assert.equal(model.idf.length, model.terms.length);
  assert.ok(model.idf.every(x => Number.isFinite(x) && x > 0));
  for (const values of [model.mean, model.scale, model.normal, model.signals, model.q]) {
    assert.equal(values.length, 5);
  }
  assert.ok(model.scale.every(x => Number.isFinite(x) && x > 0));
  assert.ok(model.q.every(x => x >= 0 && x <= 1));
  let width = model.terms.length + model.signals.length;
  for (const { w, b } of model.layers) {
    assert.equal(w.length, b.length);
    assert.ok(b.every(Number.isFinite));
    assert.ok(w.every(row => row.length === width && row.every(Number.isFinite)));
    width = b.length;
  }
  assert.equal(width, model.labels.length);
});

test('portable scores, prediction sets and review decisions match the paired Python run', () => {
  assert.ok(parity.length > 0);
  for (const [i, row] of parity.entries()) {
    const r = evaluate(row.text, row.metrics, false);
    assert.equal(row.scores.length, 5);
    assert.equal(r.scores.length, 5);
    row.scores.forEach((s, j) => close(r.scores[j], s, 'fixture ' + i + ', queue ' + j));
    assert.deepEqual(r.set, row.set, 'candidate set for fixture ' + i);
    assert.equal(r.suggested, row.suggested, 'routing decision for fixture ' + i);
  }
});

test('reject malformed text and invalid service percentages, accepting inclusive limits', () => {
  for (const text of [null, 1, {}, 'x'.repeat(801)]) {
    assert.throws(() => evaluate(text, model.normal), /800/);
  }
  for (const metrics of [null, {}, [], [1, 2, 3, 4], [0, 1, 2, 3, 4, 5],
    ...[-0.1, 100.01, NaN, Infinity, null, '2'].map(v => [1, 2, v, 3, 4])]) {
    assert.throws(() => evaluate('file sync', metrics), /percentages/);
  }
  const r = evaluate('a'.repeat(800), [0, 100, 0, 100, 0]);
  assert.ok(r.scores.every(Number.isFinite));
});

test('empty, unknown and repeated single-word tickets go to human review', () => {
  for (const text of ['', '  ', '!!', 'xyzzqv aaaaaaxyz', 'outlook OUTLOOK Outlook']) {
    const r = evaluate(text, [99, 0, 0, 0, 0]);
    assert.equal(r.suggested, false);
    assert.ok(r.reason);
    assert.deepEqual(r.matches, []);
  }
});

test('all six demo scenarios have valid rankings and guarded suggestions', () => {
  assert.equal(scenarios.length, 6);
  assert.equal(new Set(scenarios.map(s => s.name)).size, scenarios.length);
  for (const s of scenarios) {
    const r = evaluate(s.text, s.metrics);
    assert.ok(r.scores.every(x => x >= 0 && x <= 1));
    close(r.scores.reduce((a, b) => a + b), 1, s.name);
    assert.deepEqual([...r.order].sort(), [0, 1, 2, 3, 4]);
    assert.equal(r.best, r.order[0]);
    for (let i = 1; i < r.order.length; i++) {
      assert.ok(r.scores[r.order[i - 1]] >= r.scores[r.order[i]]);
    }
    assert.equal(r.suggested, !r.reason);
    if (r.suggested) {
      assert.deepEqual(r.set, [r.best]);
      assert.ok(r.scores[r.best] >= model.minScore);
      assert.ok(r.scores[r.best] - r.scores[r.order[1]] >= model.minMargin);
      assert.ok(r.known >= 2 && r.known / r.distinct >= model.minCoverage);
    }
  }
});

test('ambiguous or empty prediction sets cannot force a single team', () => {
  const { text, metrics } = scenarios[0];
  for (const cutoff of [0, 1]) {
    const api = buildAtlas({ model: { ...model, q: Array(5).fill(cutoff) }, cases });
    const r = api.evaluate(text, metrics);
    assert.equal(r.set.length, cutoff * 5);
    assert.equal(r.suggested, false);
    assert.ok(r.reason);
  }
});

test('exact case matches rank first and the retrieval index cannot change predictions', () => {
  const withoutCases = buildAtlas({ model, cases: [] });
  assert.equal(new Set(cases.map(c => c.id)).size, cases.length);
  assert.deepEqual(new Set(cases.map(c => c.label)), new Set(model.labels));
  for (const c of cases) {
    const r = evaluate(c.text, c.metrics);
    assert.equal(r.matches.length, 3);
    assert.equal(r.matches[0].id, c.id);
    close(r.matches[0].similarity, 1, c.id);
    assert.ok(r.matches[0].similarity >= r.matches[1].similarity);
    assert.ok(r.matches[1].similarity >= r.matches[2].similarity);
    assert.deepEqual(withoutCases.evaluate(c.text, c.metrics, false), evaluate(c.text, c.metrics, false));
  }
});

test('equal retrieval scores break ties by ID, independently of input order', () => {
  const c = cases[0];
  const same = ['d', 'c', 'a', 'b'].map(id => ({ ...c, id }));
  for (const rows of [same, [...same].reverse()]) {
    const api = buildAtlas({ model, cases: rows });
    assert.deepEqual(api.evaluate(c.text, c.metrics).matches.map(row => row.id), ['a', 'b', 'c']);
  }
});

test('reported sensitivity agrees with independent one-input changes to the log score ratio', () => {
  const types = new Set();
  for (const { text, metrics } of scenarios) {
    const r = evaluate(text, metrics);
    const [a, b] = r.order;
    const gap = result => Math.log(result.scores[a]) - Math.log(result.scores[b]);
    assert.ok(r.effects.length <= 5);
    let prev = Infinity;
    for (const { name, type, delta } of r.effects) {
      types.add(type);
      assert.ok(Math.abs(delta) <= prev && Math.abs(delta) >= 0.005);
      prev = Math.abs(delta);
      const changed = [...metrics];
      let rewritten = text;
      if (type === 'metric') {
        const i = model.signals.indexOf(name);
        assert.ok(i >= 0);
        changed[i] = model.normal[i];
      } else {
        rewritten = text.replace(/[a-z0-9]{2,}/gi, word => word.toLowerCase() === name ? '' : word);
      }
      close(delta, gap(r) - gap(evaluate(rewritten, changed, false)), name);
    }
  }
  assert.deepEqual(types, new Set(['word', 'metric']));
});

test('sparse numeric arrays fail validation', () => {
  const engine = require('../docs/engine.js')(globalThis.ATLAS);
  assert.throws(() => engine.evaluate('My laptop cannot connect', Array(5)), /five service percentages/);
});

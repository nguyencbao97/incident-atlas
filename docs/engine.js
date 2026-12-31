'use strict';
/* A portable implementation of the fitted Python pipeline. Runs in a browser or Node. */
(function (root, build) {
  'use strict';
  if (typeof module === 'object' && module.exports) module.exports = build;
  else root.buildAtlas = build;
})(globalThis, function buildAtlas({ model: m, cases }) {
  const vocab = new Map(m.terms.map((word, index) => [word, index]));
  const stop = new Set(m.stop);
  const tokens = text => (text.toLowerCase().match(/[a-z0-9]{2,}/g) || []).filter(x => !stop.has(x));
  const total = arr => arr.reduce((a, b) => a + b, 0);
  const clip = x => Math.max(-4, Math.min(4, x));
  const dot = (a, b) => {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
  };

  function encode(words) {
    const term = new Float64Array(m.terms.length);
    function count(key) {
      const k = vocab.get(key);
      if (k !== undefined) term[k]++;
    }
    words.forEach((w, i) => {
      count(w);
      if (i) count(words[i - 1] + ' ' + w);
    });
    for (let k = 0; k < term.length; k++) {
      if (term[k]) term[k] = (1 + Math.log(term[k])) * m.idf[k];
    }
    const norm = Math.sqrt(dot(term, term)) || 1;
    return term.map(x => x / norm);
  }

  function normalize(metrics) {
    if (!Array.isArray(metrics) || metrics.length !== 5 ||
        !Array.from(metrics).every(v => Number.isFinite(v) && v >= 0 && v <= 100)) {
      throw new Error('Enter five service percentages between 0 and 100.');
    }
    return metrics.map((v, i) => clip((Math.log1p(v) - m.mean[i]) / m.scale[i]));
  }

  function predict(language, numeric) {
    let x = [...language.map(v => v * m.textWeight), ...numeric.map(v => v * m.metricWeight)];
    m.layers.forEach((layer, i) => {
      const z = layer.w.map((weights, j) => dot(weights, x) + layer.b[j]);
      x = i < m.layers.length - 1 ? z.map(v => Math.max(0, v)) : z;
    });
    const max = Math.max(...x);
    const exp = x.map(v => Math.exp(v - max));
    const denominator = total(exp);
    return { logits: x, scores: exp.map(v => v / denominator) };
  }

  // This index is independent of classification. The same text representation
  // scores similar phrasing. A distance kernel rewards similar service conditions.
  const index = cases.map(c => ({ c, language: encode(tokens(c.text)), numeric: normalize(c.metrics) }));
  function analogues(language, numeric) {
    return index.map(row => {
      const distance = total(row.numeric.map((v, i) => (v - numeric[i]) ** 2));
      const similarity = .75 * dot(language, row.language) + .25 * Math.exp(-distance / 5);
      return { ...row.c, similarity };
    }).sort((a, b) => b.similarity - a.similarity || a.id.localeCompare(b.id)).slice(0, 3);
  }

  function evaluate(text, metrics, explain = true) {
    if (typeof text !== 'string' || text.length > 800) throw new Error('Use at most 800 characters.');
    const words = tokens(text);
    const distinct = [...new Set(words)];
    const known = distinct.filter(word => vocab.has(word));
    const language = encode(words);
    const numeric = normalize(metrics);
    const { scores, logits } = predict(language, numeric);
    const order = scores.map((_, i) => i).sort((i, j) => scores[j] - scores[i]);
    const [best, second] = order;
    const set = scores.flatMap((s, i) => 1 - s <= m.q[i] ? [i] : []);
    const margin = scores[best] - scores[second];
    let reason = '';
    if (known.length < 2 || known.length / distinct.length < m.minCoverage) {
      reason = 'Too little familiar wording. Ask for the affected app and the exact symptom.';
    } else if (set.length !== 1 || set[0] !== best) {
      reason = set.length === 0 ? 'No team cleared its calibration threshold. Confirm the symptom and service metrics.' :
        'The candidate set does not support a single top team. Have a person review the ticket.';
    } else if (scores[best] < m.minScore || margin < m.minMargin) {
      reason = 'The model cannot separate the two leading teams reliably enough.';
    }
    const result = { scores, best, order, set, suggested: !reason, reason, known: known.length, distinct: distinct.length };
    if (!explain) return result;
    result.matches = known.length >= 2 ? analogues(language, numeric) : [];
    // Change one input at a time, keeping the original top two classes fixed.
    // Report differences in their raw logit gap, not contributions to probability.
    const impact = alternative => (logits[best] - logits[second]) -
      (alternative.logits[best] - alternative.logits[second]);
    const effects = m.signals.map((name, i) => {
      const replaced = metrics.slice();
      replaced[i] = m.normal[i];
      return { name, type: 'metric', delta: impact(predict(language, normalize(replaced))) };
    });
    for (const name of known) {
      const ablated = encode(words.filter(w => w !== name));
      effects.push({ name, type: 'word', delta: impact(predict(ablated, numeric)) });
    }
    result.effects = effects.filter(d => Math.abs(d.delta) >= .005)
      .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 5);
    return result;
  }
  return { evaluate };
});

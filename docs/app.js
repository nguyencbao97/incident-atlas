'use strict';
(() => {
  const { model: m, report } = globalThis.ATLAS;
  const scenarios = globalThis.SCENARIOS;
  const { evaluate } = buildAtlas(globalThis.ATLAS);
  const $ = id => document.getElementById(id);
  const el = (name, cls, text) => {
    const node = document.createElement(name);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const percent = v => (v * 100).toFixed(1) + '%';
  const score = v => v < .0005 ? '<0.1%' : v > .9995 ? '>99.9%' : percent(v);
  const pair = (a, b) => a + ' / ' + b;
  const para = text => el('p', 'note', text);
  const incident = () => scenarios[Number($('scenario').value)];
  const controls = [];
  const current = () => controls.map(s => s.valueAsNumber);
  const meter = value => {
    const track = el('span', 'track');
    const mark = el('span', 'fill');
    mark.style.width = (100 * value) + '%';
    track.append(mark);
    return track;
  };

  scenarios.forEach(({ name }, i) => $('scenario').add(new Option(name, i)));
  m.signals.forEach((name, i) => {
    const label = el('label', 'slider');
    const input = el('input');
    const output = el('output');
    input.type = 'range';
    input.min = '0';
    input.max = i === 4 ? '20' : '50';
    input.step = '0.1';
    input.id = 'metric' + i;
    input.setAttribute('aria-label', name);
    output.setAttribute('for', input.id);
    label.append(el('span', '', name), input, output);
    controls.push(input);
    input.oninput = render;
    $('sliders').append(label);
  });

  function ranking(r) {
    $('decision').textContent = r.suggested ? 'Suggested' : 'Review needed';
    $('decision').classList.toggle('warn', !r.suggested);
    $('route').textContent = r.suggested ? m.labels[r.best] : 'Human review';
    $('reason').textContent = r.reason || 'This is the only team that passed the review criteria.';
    $('bars').replaceChildren(...r.order.map((k, rank) => {
      const row = el('div', 'bar' + (rank === 0 ? ' top' : ''));
      row.append(el('span', '', m.labels[k]), meter(r.scores[k]), el('b', '', score(r.scores[k])));
      return row;
    }));
    const candidates = r.set.map(k => m.labels[k]).join(', ') || 'None';
    $('policy').replaceChildren(
      el('b', '', 'Candidate set · ' + candidates),
      el('p', '', 'Each team has its own threshold from the calibration split. The leading team must be the only candidate, with a score of at least 50% and a 15 percentage point lead.'),
      el('p', '', 'The model recognized ' + r.known + ' of ' + r.distinct + ' distinct content words. It needs at least two and at least 18% coverage. Unknown issues can still pass these checks.')
    );
  }

  function evidence(r) {
    const [a, b] = r.order.map(k => m.labels[k]);
    $('contrast').textContent = 'Effect on the score gap between ' + a + ' and ' + b + ', in logit units.';
    const max = Math.max(.01, ...r.effects.map(e => Math.abs(e.delta)));
    $('effects').replaceChildren(...r.effects.map(e => {
      const row = el('div', 'effect' + (e.delta < 0 ? ' negative' : ''));
      row.append(el('span', '', e.type === 'word' ? '“' + e.name + '”' : e.name),
        meter(Math.abs(e.delta) / max), el('b', '', (e.delta > 0 ? '+' : '') + e.delta.toFixed(2)));
      return row;
    }));
    if (!r.effects.length) $('effects').append(para('There was no measurable score change.'));
    $('matches').replaceChildren(...r.matches.map(c => {
      const box = el('details', 'panel case');
      const heading = el('summary');
      const meta = el('div', 'sectionHead');
      meta.append(el('b', '', c.label), el('span', 'caseId', c.id));
      heading.append(meta, el('div', 'caseText', c.text), el('span', 'caseLink', 'Case notes'));
      box.append(heading, el('p', 'note', c.resolution));
      return box;
    }));
    if (!r.matches.length) $('matches').append(para('Add a few more details to find related tickets.'));
  }

  function render() {
    controls.forEach(input => {
      input.nextElementSibling.textContent = input.valueAsNumber.toFixed(1) + '%';
      input.style.setProperty('--value', (100 * input.valueAsNumber / input.max) + '%');
    });
    const text = $('text').value;
    const metrics = current();
    const r = evaluate(text, metrics);
    ranking(r);
    evidence(r);
    const typical = evaluate(text, m.normal, false);
    const outcome = s => s.suggested ? m.labels[s.best] : 'Human review';
    $('comparison').textContent = outcome(typical) === outcome(r)
      ? 'Using typical service values gives the same recommendation.'
      : 'With typical values and the same text, the result changes to ' + outcome(typical) + '.';
  }
  function apply(values) {
    controls.forEach((control, i) => control.value = values[i]);
    render();
  }
  function reset() {
    $('text').value = incident().text;
    apply(incident().metrics);
  }

  function evaluation() {
    const { test: t, challenge: c, baselines } = report;
    const stats = [
      [pair(t.correct, t.count), 'Right team ranked first'],
      [pair(t.suggestedCorrect, t.suggested), 'Correct among suggestions'],
      [String(t.count - t.suggested), 'Sent for human review']
    ];
    for (const [value, label] of stats) {
      const card = el('div', 'stat');
      card.append(el('b', '', value), el('span', '', label));
      $('summary').append(card);
    }
    const rows = [
      ['Text only', baselines.text], ['Metrics only', baselines.metrics],
      ['Combined linear', baselines.linear], ['Combined neural net', t]
    ];
    const table = el('table');
    const h = table.createTHead().insertRow();
    ['Inputs and model', 'Accuracy', 'Macro F1'].forEach(x => h.append(el('th', '', x)));
    const body = table.createTBody();
    rows.forEach(([name, result]) => {
      const tr = body.insertRow();
      tr.append(el('th', '', name), el('td', '', percent(result.accuracy)), el('td', '', result.macroF1.toFixed(3)));
    });
    $('benchmark').append(table);
    const diff = t.correct - Math.round(t.count * baselines.linear.accuracy);
    $('gain').textContent = 'The neural net got ' + diff + ' more tickets right than the linear model with both inputs. That small difference may not carry over to new data.';
    const matrix = el('table');
    const head = matrix.createTHead().insertRow();
    const shortNames = ['ID', 'Mail', 'Device', 'Collab', 'Net'];
    ['', ...shortNames].forEach(key => head.append(el('th', '', key)));
    const grid = matrix.createTBody();
    t.confusion.forEach((row, i) => {
      const tr = grid.insertRow();
      tr.append(el('th', '', m.labels[i]));
      row.forEach((value, j) => {
        const v = el('td', i === j ? 'correct' : value ? 'miss' : '', value);
        v.title = m.labels[i] + ' to ' + m.labels[j];
        tr.append(v);
      });
    });
    $('confusion').append(matrix);
    $('quality').append(para('The model suggested a team for ' + t.suggested + ' of ' + t.count + ' tickets. The rest needed review.'),
      para('The candidate set contained the intended team ' + percent(t.setCoverage) + ' of the time, below the 90% calibration target. Different symptom templates and repeated phrasing can change how often the model defers.'));
    $('challenge').append(para('On separately written tickets, the model ranked the right team first for ' + c.correct + ' of ' + c.count +
      ' supported cases. It made ' + c.suggested + ' suggestions and ' + c.suggestedCorrect + ' were correct.'),
      para('It deferred ' + c.outOfScopeReviewed + ' of ' + c.outOfScope + ' unrelated requests. This small exercise cannot establish reliable detection of unfamiliar topics.'));
  }

  function view(isLab) {
    $('lab').hidden = !isLab;
    $('results').hidden = isLab;
    $('labTab').setAttribute('aria-pressed', String(isLab));
    $('resultsTab').setAttribute('aria-pressed', String(!isLab));
  }
  $('labTab').onclick = () => view(true);
  $('resultsTab').onclick = () => view(false);
  $('scenario').onchange = $('reset').onclick = reset;
  $('normal').onclick = () => apply(m.normal);
  $('text').oninput = render;
  $('explain').onclick = () => {
    $('policy').hidden = !$('policy').hidden;
    $('explain').setAttribute('aria-expanded', String(!$('policy').hidden));
    $('explain').querySelector('span').textContent = $('policy').hidden ? '+' : '−';
  };
  evaluation();
  reset();
})();

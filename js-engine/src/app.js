// app.js: the page. It never touches the model directly; it sends commands
// to the training worker and draws what comes back.
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const PRESETS = {
    tiny: { C: 32, L: 2, NH: 2, T: 32, B: 8 },
    small: { C: 48, L: 2, NH: 4, T: 32, B: 8 },
    medium: { C: 64, L: 3, NH: 4, T: 48, B: 8 },
  };
  const PROMPTS = {
    stories: 'Once upon a time, there was a',
    arithmetic: '23+41=',
    custom: '',
  };
  const ACCENT = [106, 168, 255];
  const CELL_BG = [24, 28, 38];
  const CLASSES = [
    { name: 'vowels', color: [255, 176, 87], test: (c) => /[aeiouAEIOU]/.test(c) },
    { name: 'consonants', color: [106, 168, 255], test: (c) => /[a-zA-Z]/.test(c) },
    { name: 'digits', color: [110, 220, 160], test: (c) => /[0-9]/.test(c) },
    { name: 'space & newline', color: [141, 149, 168], test: (c) => /\s/.test(c) },
    { name: 'punctuation', color: [240, 120, 200], test: () => true },
  ];

  const S = {
    ready: false,
    running: false,
    generating: false,
    vocab: [],
    cfg: null,
    step: 0,
    train: [], // [step, loss]
    val: [],   // [step, loss]
    samples: [],
    msPerStep: 0,
    tokensPerStep: 0,
    head: { l: 0, h: 0 },
    query: null,
    insp: null,
    inspectId: 0,
    genNode: null,
    corpus: 'stories',
  };

  let worker;
  const show = (ch) => (ch === '\n' ? '↵' : ch === ' ' ? '␣' : ch === '\t' ? '⇥' : ch);
  const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  const temperature = () => Number($('temp').value);

  function fitCanvas(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  // ------------------------------------------------------------ setup

  function loadCorpus() {
    const kind = $('corpus').value;
    if (kind === 'stories') $('text').value = makeStories(1500, 7);
    else if (kind === 'arithmetic') $('text').value = makeArithmetic(7);
    else if (S.corpus !== 'custom') $('text').value = '';
    S.corpus = kind;
    $('prompt').value = PROMPTS[kind];
    updateTextStats();
  }

  function updateTextStats() {
    const text = $('text').value;
    const distinct = new Set(text).size;
    $('text-stats').textContent = text.length
      ? `${text.length.toLocaleString()} characters, ${distinct} distinct (that is the vocabulary)`
      : 'Paste some text, then press Reset to build a model for it.';
  }

  function init() {
    setRunning(false);
    S.ready = false;
    $('play').disabled = true;
    $('generate').disabled = true;
    const text = $('text').value;
    if (text.length < 1000) {
      $('text-stats').textContent = 'Need at least 1,000 characters of text to train on.';
      return;
    }
    worker.postMessage({
      type: 'init',
      text,
      cfg: PRESETS[$('preset').value],
      lr: Number($('lr').value),
      seed: (Math.random() * 2 ** 31) | 0,
    });
  }

  function setRunning(on) {
    S.running = on && S.ready;
    if (worker) worker.postMessage({ type: 'run', on: S.running });
    $('play').textContent = S.running ? '❚❚ Pause' : '▶ Train';
  }

  // ------------------------------------------------------------ worker messages

  function onMessage(e) {
    const m = e.data;
    switch (m.type) {
      case 'ready':
        Object.assign(S, {
          ready: true, vocab: m.vocab, cfg: m.cfg, numParams: m.numParams, batch: m.batch,
          nTrain: m.nTrain, nVal: m.nVal, base: Math.log(m.cfg.V),
          step: 0, train: [], val: [], samples: [], insp: null, query: null, head: { l: 0, h: 0 },
          msPerStep: 0,
        });
        $('play').disabled = false;
        $('generate').disabled = false;
        $('gen-out').hidden = true;
        renderCard();
        buildHeadButtons();
        renderSamples();
        updatePromptNote();
        requestInspect();
        scheduleDraw();
        break;
      case 'progress':
        S.step = m.step;
        for (const point of m.losses) S.train.push(point);
        S.msPerStep = m.msPerStep;
        S.tokensPerStep = m.tokensPerStep;
        scheduleDraw();
        break;
      case 'val':
        S.val.push([m.step, m.loss]);
        scheduleDraw();
        break;
      case 'sample':
        S.samples.unshift({ step: m.step, text: m.text });
        if (S.samples.length > 40) S.samples.pop();
        renderSamples();
        break;
      case 'inspect':
        if (m.id === S.inspectId) {
          S.insp = m;
          renderInspect();
        }
        break;
      case 'gen':
        if (S.genNode) {
          S.genNode.data += m.text;
          $('gen-out').scrollTop = $('gen-out').scrollHeight;
        }
        break;
      case 'genDone':
        S.generating = false;
        $('generate').textContent = 'Generate';
        break;
    }
  }

  function requestInspect() {
    if (!S.ready) return;
    S.inspectId++;
    worker.postMessage({ type: 'inspect', id: S.inspectId, prompt: $('prompt').value, temperature: temperature() });
  }

  // ------------------------------------------------------------ model card + samples

  function renderCard() {
    const c = S.cfg;
    const rows = [
      ['Vocabulary', `${c.V} characters`],
      ['Context', `${c.T} characters`],
      ['Layers', c.L],
      ['Heads', `${c.NH} per layer`],
      ['Width', `${c.C} numbers / token`],
      ['Parameters', S.numParams.toLocaleString()],
      ['Train / val', `${S.nTrain.toLocaleString()} / ${S.nVal.toLocaleString()}`],
    ];
    $('model-card').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  }

  function renderSamples() {
    const list = $('samples');
    list.innerHTML = '';
    for (const s of S.samples) {
      const li = document.createElement('li');
      const step = document.createElement('span');
      step.className = 'step';
      step.textContent = s.step === 0 ? 'step 0 · random weights' : `step ${s.step.toLocaleString()}`;
      const pre = document.createElement('pre');
      pre.textContent = s.text;
      li.append(step, pre);
      list.appendChild(li);
    }
  }

  // ------------------------------------------------------------ loss chart

  let drawPending = false;
  function scheduleDraw() {
    if (drawPending) return;
    drawPending = true;
    // A timer rather than requestAnimationFrame, so the numbers stay current
    // even while the tab is in the background.
    setTimeout(() => {
      drawPending = false;
      drawChart();
      updateStats();
    }, 60);
  }

  function smoothed() {
    const out = [];
    let ema = null;
    for (const [s, l] of S.train) {
      ema = ema === null ? l : ema * 0.95 + l * 0.05;
      out.push([s, ema]);
    }
    return out;
  }

  function drawChart() {
    const W = $('chart-wrap').clientWidth;
    const H = 210;
    const ctx = fitCanvas($('chart'), W, H);
    const padL = 30, padB = 20, padT = 8, padR = 8;
    const maxStep = Math.max(100, S.step);
    let maxY = S.base ? S.base * 1.1 : 4;
    for (const [, l] of S.val) maxY = Math.max(maxY, l);
    const x = (s) => padL + (s / maxStep) * (W - padL - padR);
    const y = (l) => padT + (1 - Math.min(l, maxY) / maxY) * (H - padT - padB);

    ctx.font = '11px ui-monospace, Consolas, monospace';
    ctx.fillStyle = '#8d95a8';
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (let v = 0; v <= maxY; v += maxY > 3 ? 1 : 0.5) {
      ctx.beginPath();
      ctx.moveTo(padL, Math.round(y(v)) + 0.5);
      ctx.lineTo(W - padR, Math.round(y(v)) + 0.5);
      ctx.stroke();
      ctx.fillText(v.toFixed(v % 1 ? 1 : 0), padL - 6, y(v) + 4);
    }
    ctx.textAlign = 'center';
    ctx.fillText('0', x(0), H - 5);
    ctx.fillText(maxStep.toLocaleString() + ' steps', W - 40, H - 5);

    if (S.base) {
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(141,149,168,0.8)';
      ctx.beginPath();
      ctx.moveTo(padL, y(S.base));
      ctx.lineTo(W - padR, y(S.base));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const line = (points, color, width) => {
      if (points.length < 2) return;
      const stride = Math.max(1, Math.floor(points.length / (W * 1.5)));
      ctx.beginPath();
      for (let i = 0; i < points.length; i += stride) {
        const [s, l] = points[i];
        if (i === 0) ctx.moveTo(x(s), y(l));
        else ctx.lineTo(x(s), y(l));
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    line(S.train, 'rgba(231,233,239,0.15)', 1);
    line(smoothed(), '#e7e9ef', 1.8);
    line(S.val, rgb(ACCENT), 2);
    ctx.fillStyle = rgb(ACCENT);
    for (const [s, l] of S.val) {
      ctx.beginPath();
      ctx.arc(x(s), y(l), 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function updateStats() {
    $('steps').textContent = S.step.toLocaleString();
    const sm = smoothed();
    const tl = sm.length ? sm[sm.length - 1][1] : null;
    const vl = S.val.length ? S.val[S.val.length - 1][1] : null;
    $('train-loss').textContent = tl === null ? '–' : tl.toFixed(3);
    $('val-loss').textContent = vl === null ? '–' : vl.toFixed(3);
    const ref = vl ?? tl;
    $('ppl').textContent = ref === null ? '–' : Math.exp(ref).toFixed(2);
    $('speed').textContent = S.msPerStep
      ? `${S.msPerStep.toFixed(0)} ms / step · ${Math.round((S.tokensPerStep / S.msPerStep) * 1000).toLocaleString()} tokens / s`
      : '';
  }

  // ------------------------------------------------------------ inspector

  function updatePromptNote() {
    const prompt = $('prompt').value;
    const vocab = new Set(S.vocab);
    const unknown = [...new Set([...prompt].filter((c) => !vocab.has(c)))];
    const notes = [];
    if (unknown.length) notes.push(`Skipping characters the model has never seen: ${unknown.map(show).join(' ')}`);
    const known = [...prompt].filter((c) => vocab.has(c)).length;
    if (S.cfg && known > S.cfg.T) notes.push(`Only the last ${S.cfg.T} characters fit in the model's context window.`);
    if (!prompt) notes.push('Type a prompt to see what the model predicts next.');
    $('prompt-note').textContent = notes.join(' ');
  }

  function buildHeadButtons() {
    const wrap = $('heads');
    wrap.innerHTML = '';
    wrap.style.gridTemplateColumns = `repeat(${Math.min(S.cfg.NH * S.cfg.L, 8)}, 1fr)`;
    for (let l = 0; l < S.cfg.L; l++) {
      for (let h = 0; h < S.cfg.NH; h++) {
        const b = document.createElement('button');
        b.dataset.l = l;
        b.dataset.h = h;
        b.title = `Layer ${l + 1}, head ${h + 1}`;
        b.innerHTML = `<canvas width="48" height="48"></canvas><span>L${l + 1} · H${h + 1}</span>`;
        b.onclick = () => {
          S.head = { l, h };
          renderInspect();
        };
        wrap.appendChild(b);
      }
    }
  }

  const heatColor = (w) => {
    const a = Math.sqrt(Math.max(0, Math.min(1, w)));
    return CELL_BG.map((c, i) => Math.round(c + (ACCENT[i] - c) * a));
  };

  function drawMatrix(canvas, mat, n) {
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(n, n);
    for (let k = 0; k < n * n; k++) {
      const r = Math.floor(k / n);
      const c = k % n;
      const col = c <= r ? heatColor(mat[k]) : [18, 21, 29];
      img.data.set([col[0], col[1], col[2], 255], k * 4);
    }
    const tmp = document.createElement('canvas');
    tmp.width = tmp.height = n;
    tmp.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
  }

  function renderInspect() {
    const d = S.insp;
    if (!d) return;
    renderProbs(d);
    renderAttention(d);
    drawEmbedding(d);
  }

  function renderProbs(d) {
    const list = $('probs');
    list.innerHTML = '';
    if (!d.probs) return;
    const order = [...d.probs.keys()].sort((a, b) => d.probs[b] - d.probs[a]).slice(0, 10);
    for (const i of order) {
      const p = d.probs[i];
      const li = document.createElement('li');
      li.innerHTML = `<span class="ch"></span><span class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span class="pc">${(p * 100).toFixed(1)}%</span>`;
      li.firstChild.textContent = show(d.vocab[i]);
      list.appendChild(li);
    }
  }

  function renderAttention(d) {
    const { l, h } = S.head;
    document.querySelectorAll('#heads button').forEach((b) => {
      const on = +b.dataset.l === l && +b.dataset.h === h;
      b.classList.toggle('on', on);
      if (d.attention) drawMatrix(b.querySelector('canvas'), d.attention[+b.dataset.l][+b.dataset.h], d.n);
      else b.querySelector('canvas').getContext('2d').clearRect(0, 0, 48, 48);
    });

    const textEl = $('attn-text');
    textEl.innerHTML = '';
    const canvas = $('attn');
    if (!d.attention) {
      fitCanvas(canvas, 1, 1);
      return;
    }
    const n = d.n;
    const mat = d.attention[l][h];
    const q = S.query !== null && S.query < n ? S.query : n - 1;

    // The prompt as text, shaded by how much the chosen character attends to each one.
    d.chars.forEach((ch, j) => {
      const span = document.createElement('span');
      span.textContent = ch === '\n' ? '↵' : ch;
      const w = j <= q ? mat[q * n + j] : 0;
      span.style.background = rgb(ACCENT, Math.min(0.95, Math.sqrt(w) * 0.9));
      if (j === q) span.className = 'q';
      span.title = `"${show(d.chars[q])}" → "${show(ch)}": ${(w * 100).toFixed(1)}%`;
      span.onmouseenter = () => {
        S.query = j;
        renderAttention(d);
      };
      textEl.appendChild(span);
    });

    // The full matrix with labels: rows look at columns.
    const size = Math.min($('attn-wrap').clientWidth, 460);
    const m = 16;
    const cell = (size - m) / n;
    const ctx = fitCanvas(canvas, size, size);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c <= r; c++) {
        ctx.fillStyle = rgb(heatColor(mat[r * n + c]));
        ctx.fillRect(m + c * cell, m + r * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    ctx.strokeStyle = 'rgb(255,176,87)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(m + 0.5, m + q * cell + 0.5, (q + 1) * cell - 1, cell - 1);
    if (cell >= 7) {
      ctx.fillStyle = '#8d95a8';
      ctx.font = `${Math.min(11, cell)}px ui-monospace, Consolas, monospace`;
      ctx.textAlign = 'center';
      for (let i = 0; i < n; i++) {
        const label = show(d.chars[i]);
        ctx.fillText(label, m + i * cell + cell / 2, m - 4);
        ctx.fillText(label, m / 2, m + i * cell + cell / 2 + 4);
      }
    }
    canvas.onmousemove = (e) => {
      const r = Math.floor((e.offsetY - m) / cell);
      if (r >= 0 && r < n && r !== S.query) {
        S.query = r;
        renderAttention(d);
      }
    };
  }

  function drawEmbedding(d) {
    const pts = d.embedding;
    const size = Math.min($('emb-wrap').clientWidth, 380);
    const ctx = fitCanvas($('emb'), size, size);
    if (!pts || !pts.length) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [px, py] of pts) {
      minX = Math.min(minX, px); maxX = Math.max(maxX, px);
      minY = Math.min(minY, py); maxY = Math.max(maxY, py);
    }
    const pad = 16;
    const sx = (v) => pad + ((v - minX) / (maxX - minX || 1)) * (size - 2 * pad);
    const sy = (v) => pad + ((v - minY) / (maxY - minY || 1)) * (size - 2 * pad);
    ctx.font = '13px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    pts.forEach(([px, py], i) => {
      const ch = d.vocab[i];
      const cls = CLASSES.find((c) => c.test(ch));
      ctx.fillStyle = rgb(cls.color, 0.95);
      ctx.fillText(show(ch), sx(px), sy(py));
    });
  }

  function renderEmbeddingLegend() {
    $('emb-legend').innerHTML = CLASSES
      .map((c) => `<span class="dot" style="background:${rgb(c.color)}"></span>${c.name}`)
      .join(' ');
  }

  // ------------------------------------------------------------ wiring

  function bind() {
    $('play').onclick = () => setRunning(!S.running);
    $('reset').onclick = init;
    $('corpus').onchange = () => {
      loadCorpus();
      init();
    };
    $('text').oninput = () => {
      if ($('corpus').value !== 'custom') {
        $('corpus').value = 'custom';
        S.corpus = 'custom';
      }
      updateTextStats();
    };
    $('text').onchange = init;
    $('preset').onchange = init;
    $('lr').onchange = () => worker.postMessage({ type: 'lr', lr: Number($('lr').value) });

    let t = null;
    $('prompt').oninput = () => {
      S.query = null;
      updatePromptNote();
      clearTimeout(t);
      t = setTimeout(requestInspect, 120);
    };
    $('temp').oninput = () => {
      $('temp-out').textContent = Number($('temp').value).toFixed(1);
      requestInspect();
    };
    $('generate').onclick = () => {
      if (S.generating) {
        worker.postMessage({ type: 'stopGenerate' });
        return;
      }
      S.generating = true;
      $('generate').textContent = 'Stop';
      const out = $('gen-out');
      out.hidden = false;
      out.innerHTML = '';
      const p = document.createElement('span');
      p.className = 'p';
      p.textContent = $('prompt').value;
      S.genNode = document.createTextNode('');
      out.append(p, S.genNode);
      worker.postMessage({ type: 'generate', prompt: $('prompt').value, length: 300, temperature: temperature() });
    };

    document.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !/INPUT|SELECT|BUTTON|TEXTAREA/.test(document.activeElement.tagName)) {
        e.preventDefault();
        if (S.ready) setRunning(!S.running);
      }
    });
    window.addEventListener('resize', () => {
      scheduleDraw();
      renderInspect();
    });

    // Keep the inspector live while the model trains.
    setInterval(() => {
      if (S.running && !S.generating) requestInspect();
    }, 800);
  }

  function start() {
    renderEmbeddingLegend();
    bind();
    loadCorpus();
    try {
      worker = new Worker('src/worker.js');
    } catch (err) {
      $('worker-error').hidden = false;
      return;
    }
    worker.onmessage = onMessage;
    worker.onerror = (e) => {
      console.error('worker error:', e.message);
      if (location.protocol === 'file:') $('worker-error').hidden = false;
    };
    init();
    scheduleDraw();
  }

  start();
})();

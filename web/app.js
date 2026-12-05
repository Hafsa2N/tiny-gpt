// tiny-gpt dashboard. Talks to the Python backend:
//   GET /api/state, GET /api/events (SSE), POST /api/inspect, /api/generate (streamed),
//   /api/tokenize, /api/train, GET /api/merges

const $ = (id) => document.getElementById(id);
const BLUE = [106, 168, 255];
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// Make a token readable: show newlines and control bytes.
const vis = (t) => t.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/[\x00-\x1f\x7f]/g, '·');
const kfmt = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 1e5 ? 0 : 1) + 'k' : String(n));
const tokenHue = (id) => (id * 47) % 360;

const S = {
  info: null,
  history: { loss: [], eval: [], samples: [] },
  running: false,
  last: null, // last step event
  insp: null,
  head: { l: 0, h: 0 },
  query: null,
  merges: [],
  gen: null, // AbortController while generating
};

// ------------------------------------------------------------------ api

const JSON_HEADERS = { 'Content-Type': 'application/json' };
const post = (url, body) =>
  fetch(url, { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body) }).then((r) => r.json());

async function loadState() {
  const st = await fetch('/api/state').then((r) => r.json());
  applyState(st);
}

function applyState(st) {
  S.info = st;
  S.history = st.history;
  S.running = st.running;
  S.last = null;
  S.query = null;
  S.head = { l: 0, h: 0 };
  S.saved = st.saved;
  // Demo mode: no training controls at all, just a badge and (optionally) a link to the code.
  $('train-actions').hidden = st.demo;
  $('demo-actions').hidden = !st.demo;
  if (st.demo && st.repo_url && /^https:\/\//.test(st.repo_url)) {
    $('repo-link').href = st.repo_url;
    $('repo-link').hidden = false;
  }
  $('train').disabled = !st.can_train;
  $('reset').disabled = !st.can_train;
  $('preset').disabled = !st.can_train;
  $('train').title = st.can_train ? '' : 'Loaded for generation only. Start the server with --data to keep training.';
  $('gen').disabled = false;
  renderPresets();
  renderChip();
  renderArch();
  renderSamples();
  buildHeads();
  renderStatus();
  drawLoss();
  inspect();
  loadMerges();
}

function connectEvents() {
  const es = new EventSource('/api/events');
  es.onopen = loadState; // also re-syncs after a server restart
  es.addEventListener('step', (e) => {
    const d = JSON.parse(e.data);
    S.last = d;
    S.history.loss.push([d.step, d.loss]);
    scheduleLoss();
    renderStatus();
  });
  es.addEventListener('eval', (e) => {
    S.history.eval.push(JSON.parse(e.data));
    scheduleLoss();
  });
  es.addEventListener('sample', (e) => {
    S.history.samples.push(JSON.parse(e.data));
    renderSamples();
  });
  es.addEventListener('status', (e) => {
    const d = JSON.parse(e.data);
    if ('running' in d) S.running = d.running;
    if (d.saved) S.saved = d.saved;
    renderStatus();
  });
  es.addEventListener('reset', (e) => applyState(JSON.parse(e.data)));
  es.onerror = () => {
    $('status-text').textContent = 'reconnecting…';
    $('dot').className = 'dot';
  };
}

// ------------------------------------------------------------------ header

function renderPresets() {
  const sel = $('preset');
  sel.innerHTML = S.info.presets.map((p) => `<option value="${p}">${p}</option>`).join('');
  sel.value = S.info.preset;
}

function renderChip() {
  const c = S.info.config;
  $('model-chip').textContent =
    `${c.n_layer} layers · ${c.n_head} heads · d${c.n_embd} · ctx ${c.block_size} · ` +
    `${kfmt(S.info.params.total)} params · BPE ${c.vocab_size}`;
}

function renderStatus() {
  const loss = S.history.loss;
  const n = loss.length ? loss[loss.length - 1][0] : S.info ? S.info.step : 0;
  const speed = S.last ? ` · ${kfmt(S.last.tokens_per_sec)} tok/s` : '';
  const max = S.info ? S.info.train.max_steps : 0;
  const state = S.running ? 'training' : n >= max && max ? 'done' : 'paused';
  const saved = !S.running && S.saved ? ` · saved @ ${S.saved.step.toLocaleString()}` : '';
  const src = S.info && S.info.source ? ` · ${S.info.source}` : '';
  if (S.info && S.info.demo) {
    $('status-text').textContent = `trained for ${n.toLocaleString()} steps${src}`;
    $('dot').className = 'dot';
    return;
  }
  $('status-text').textContent = `${state} · step ${n.toLocaleString()} / ${max.toLocaleString()}${S.running ? speed : saved}${src}`;
  $('dot').className = 'dot' + (S.running ? ' on' : '');
  $('train').textContent = S.running ? 'Pause' : 'Train';
}

// ------------------------------------------------------------------ loss chart

let lossPending = false;
function scheduleLoss() {
  if (lossPending) return;
  lossPending = true;
  setTimeout(() => {
    lossPending = false;
    drawLoss();
  }, 80);
}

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

function niceStep(range, target) {
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
}

function drawLoss() {
  if (!S.info) return;
  const wrap = $('loss-wrap');
  const W = wrap.clientWidth;
  const H = wrap.clientHeight;
  const ctx = fitCanvas($('loss'), W, H);
  const pad = { l: 34, r: 56, t: 6, b: 22 };
  const loss = S.history.loss;
  const evals = S.history.eval;
  const chance = Math.log(S.info.config.vocab_size);
  const maxStep = Math.max(100, loss.length ? loss[loss.length - 1][0] : 0);
  const maxY = chance * 1.04;
  const x = (s) => pad.l + (s / maxStep) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - Math.min(v, maxY) / maxY) * (H - pad.t - pad.b);

  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.lineWidth = 1;
  // grid
  const ys = niceStep(maxY, 5);
  ctx.textAlign = 'right';
  for (let v = 0; v <= maxY; v += ys) {
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.beginPath();
    ctx.moveTo(pad.l, Math.round(y(v)) + 0.5);
    ctx.lineTo(W - pad.r, Math.round(y(v)) + 0.5);
    ctx.stroke();
    ctx.fillStyle = '#7c8496';
    ctx.fillText(v.toFixed(0), pad.l - 8, y(v) + 4);
  }
  const xs = niceStep(maxStep, 6);
  ctx.textAlign = 'center';
  for (let s = 0; s <= maxStep; s += xs) ctx.fillText(s.toLocaleString(), x(s), H - 5);

  // chance line
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(124,132,150,0.7)';
  ctx.beginPath();
  ctx.moveTo(pad.l, y(chance));
  ctx.lineTo(W - pad.r, y(chance));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.textAlign = 'left';
  ctx.fillStyle = '#7c8496';
  ctx.fillText('chance', W - pad.r + 6, y(chance) + 4);

  const path = (pts, color, width) => {
    if (pts.length < 2) return;
    const stride = Math.max(1, Math.floor(pts.length / (W * 2)));
    ctx.beginPath();
    for (let i = 0; i < pts.length; i += stride) {
      const [s, v] = pts[i];
      i === 0 ? ctx.moveTo(x(s), y(v)) : ctx.lineTo(x(s), y(v));
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };
  path(loss, 'rgba(232,234,240,0.13)', 1);
  let ema = null;
  const smooth = loss.map(([s, v]) => [s, (ema = ema === null ? v : ema * 0.93 + v * 0.07)]);
  path(smooth, '#e8eaf0', 1.8);
  path(evals.map((e) => [e.step, e.val]), rgba(BLUE, 1), 2);
  ctx.fillStyle = rgba(BLUE, 1);
  for (const e of evals) {
    ctx.beginPath();
    ctx.arc(x(e.step), y(e.val), 2.4, 0, Math.PI * 2);
    ctx.fill();
  }
  // end labels
  const lastVal = evals[evals.length - 1];
  if (smooth.length) {
    ctx.fillStyle = '#e8eaf0';
    ctx.fillText('train', W - pad.r + 6, y(smooth[smooth.length - 1][1]) + 4);
  }
  if (lastVal) {
    ctx.fillStyle = rgba(BLUE, 1);
    ctx.fillText('val', W - pad.r + 6, y(lastVal.val) + 14);
  }

  $('k-train').textContent = smooth.length ? smooth[smooth.length - 1][1].toFixed(3) : '–';
  $('k-val').textContent = lastVal ? lastVal.val.toFixed(3) : '–';
  $('k-lr').textContent = S.last ? S.last.lr.toExponential(1) : '–';
  $('k-speed').textContent = S.last ? kfmt(S.last.tokens_per_sec) : '–';
}

// ------------------------------------------------------------------ architecture

function renderArch() {
  const c = S.info.config;
  const p = S.info.params;
  const share = (n) => `<span class="share"><i style="width:${((n / p.total) * 100).toFixed(1)}%"></i></span>`;
  const node = (name, detail, n, cls = '') =>
    `<div class="node ${cls}"><span>${name}</span><small>${detail}</small>${n !== undefined ? share(n) : ''}</div>`;
  const layerTotal = p.attention_per_layer + p.mlp_per_layer + p.layernorm_per_layer;
  $('arch').innerHTML = [
    node('Tokens', `BPE · ${c.vocab_size} vocab`, undefined, 'io'),
    node('Token embedding', `${c.vocab_size}×${c.n_embd} · ${kfmt(p.token_embedding)}`, p.token_embedding),
    node('+ Position embedding', `${c.block_size}×${c.n_embd} · ${kfmt(p.position_embedding)}`, p.position_embedding),
    `<div class="repeat" data-n="× ${c.n_layer} layers · ${kfmt(layerTotal * c.n_layer)}">`,
    node(`<em>LN →</em> Self-attention · ${c.n_head} heads <em>+ residual</em>`, kfmt(p.attention_per_layer), p.attention_per_layer * c.n_layer),
    node(`<em>LN →</em> MLP ${c.n_embd}→${4 * c.n_embd}→${c.n_embd} <em>+ residual</em>`, kfmt(p.mlp_per_layer), p.mlp_per_layer * c.n_layer),
    '</div>',
    node('<em>LN →</em> Output logits', 'tied · 0'),
    node('Softmax → next token', `${c.vocab_size} probabilities`, undefined, 'io'),
  ].join('');
}

// ------------------------------------------------------------------ samples

function renderSamples() {
  const all = S.history.samples;
  const now = all[all.length - 1];
  $('sample-now').innerHTML = now
    ? `<span class="step">step ${now.step.toLocaleString()}</span>${esc(vis(now.text).replace(/↵/g, '\n'))}`
    : '<span class="empty">–</span>';
  $('sample-list').innerHTML = all
    .slice(0, -1)
    .reverse()
    .map((s) => `<li><span>${s.step.toLocaleString()}</span><p>${esc(vis(s.text))}</p></li>`)
    .join('');
}

// ------------------------------------------------------------------ inspection

let inspectTimer = null;
let inspectSeq = 0;
function inspect() {
  clearTimeout(inspectTimer);
  inspectTimer = setTimeout(async () => {
    const seq = ++inspectSeq;
    const d = await post('/api/inspect', { prompt: $('prompt').value, temperature: Number($('temp').value) });
    if (seq !== inspectSeq) return;
    S.insp = d;
    renderNext();
    renderAttention();
    renderLens();
  }, 150);
}

function chip(t, extra = '') {
  const h = tokenHue(t.id);
  const text = esc(vis(t.text)).replace(/^ /, '<span class="ws">·</span>');
  return `<span class="tk ${extra}" style="background:hsla(${h},45%,45%,.2)" title="token ${t.id}">${text}</span>`;
}

function renderNext() {
  const d = S.insp;
  $('next').innerHTML = (d.next || [])
    .slice(0, 9)
    .map((n) => `<li><span class="t">${esc(vis(n.token)).replace(/^ /, '<span class="ws">·</span>')}</span><span class="b"><i style="width:${(n.p * 100).toFixed(1)}%"></i></span><span class="p">${(n.p * 100).toFixed(1)}%</span></li>`)
    .join('');
  if (!S.gen) $('gen-out').innerHTML = (d.tokens || []).map((t) => chip(t, 'prompt')).join('');
}

function buildHeads() {
  const { n_layer: L, n_head: H } = S.info.config;
  const wrap = $('heads');
  wrap.style.gridTemplateColumns = `repeat(${H}, 50px)`; // one row per layer, one column per head
  wrap.innerHTML = '';
  for (let l = 0; l < L; l++) {
    for (let h = 0; h < H; h++) {
      const b = document.createElement('button');
      b.dataset.l = l;
      b.dataset.h = h;
      b.innerHTML = `<canvas width="40" height="40"></canvas>L${l + 1}·H${h + 1}`;
      b.onclick = () => {
        S.head = { l, h };
        renderAttention();
      };
      wrap.appendChild(b);
    }
  }
}

function drawMini(canvas, mat) {
  const n = mat.length;
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(n, n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const a = c <= r ? Math.sqrt(mat[r][c]) : 0;
      const k = (r * n + c) * 4;
      img.data[k] = 23 + (BLUE[0] - 23) * a;
      img.data[k + 1] = 27 + (BLUE[1] - 27) * a;
      img.data[k + 2] = 36 + (BLUE[2] - 36) * a;
      img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function renderAttention() {
  const d = S.insp;
  const svg = $('arcs');
  if (!d || !d.attention) {
    svg.innerHTML = '';
    return;
  }
  document.querySelectorAll('#heads button').forEach((b) => {
    const l = +b.dataset.l;
    const h = +b.dataset.h;
    b.classList.toggle('on', l === S.head.l && h === S.head.h);
    drawMini(b.querySelector('canvas'), d.attention[l][h]);
  });

  const toks = d.tokens.map((t) => vis(t.text));
  const n = toks.length;
  const q = S.query !== null && S.query < n ? S.query : n - 1;
  const row = d.attention[S.head.l][S.head.h][q];
  const CW = 7.9;
  const xs = [];
  let x = 6;
  const widths = toks.map((t) => Math.max(16, t.length * CW + 8));
  widths.forEach((w) => {
    xs.push(x + w / 2);
    x += w + 2;
  });
  const W = x + 6;
  const maxSpan = Math.max(...row.map((w, k) => (k <= q ? Math.abs(xs[q] - xs[k]) : 0)), 40);
  const arcH = Math.min(170, maxSpan * 0.45 + 18);
  const H = arcH + 34;
  const base = H - 24;
  svg.setAttribute('width', W);
  svg.setAttribute('height', H);

  let html = '';
  row.forEach((w, k) => {
    if (k > q || w < 0.01) return;
    const op = (0.15 + 0.85 * Math.sqrt(w)).toFixed(2);
    const sw = (0.6 + w * 7).toFixed(2);
    if (k === q) {
      html += `<circle cx="${xs[q]}" cy="${base - 10}" r="${(3 + w * 8).toFixed(1)}" fill="none" stroke="${rgba(BLUE, op)}" stroke-width="${sw}"/>`;
      return;
    }
    const h = Math.min(arcH, Math.abs(xs[q] - xs[k]) * 0.45 + 12);
    html += `<path d="M${xs[q]},${base - 4} Q${(xs[q] + xs[k]) / 2},${base - 4 - h * 2} ${xs[k]},${base - 4}" fill="none" stroke="${rgba(BLUE, op)}" stroke-width="${sw}" stroke-linecap="round"><title>${(w * 100).toFixed(1)}%</title></path>`;
  });
  toks.forEach((t, k) => {
    const cls = k === q ? 'q' : '';
    html += `<g class="${cls}"><text x="${xs[k]}" y="${base + 14}" text-anchor="middle" xml:space="preserve">${esc(t)}</text>` +
      `<rect class="hit" data-k="${k}" x="${xs[k] - widths[k] / 2}" y="0" width="${widths[k]}" height="${H}"/></g>`;
  });
  svg.innerHTML = html;
  svg.querySelectorAll('rect.hit').forEach((r) => {
    r.onmouseenter = () => {
      S.query = +r.dataset.k;
      renderAttention();
    };
  });
}

function renderLens() {
  const d = S.insp;
  const grid = $('lens');
  if (!d || !d.lens) {
    grid.innerHTML = '';
    return;
  }
  const n = d.tokens.length;
  const cols = Math.min(n, 9);
  const start = n - cols;
  grid.style.gridTemplateColumns = `auto repeat(${cols}, minmax(46px, 1fr))`;
  let html = '<span></span>';
  for (let i = start; i < n; i++) html += `<span class="h" title="input token">${esc(vis(d.tokens[i].text))}</span>`;
  // top row = last layer, bottom row = raw embedding
  for (let layer = d.lens.length - 1; layer >= 0; layer--) {
    html += `<span class="rl">${layer === 0 ? 'embed' : 'layer ' + layer}</span>`;
    for (let i = start; i < n; i++) {
      const cell = d.lens[layer][i];
      const actual = i + 1 < n ? d.tokens[i + 1].text : null;
      const hit = actual !== null && cell.token === actual;
      html += `<span class="c" style="background:${rgba(BLUE, Math.min(0.85, cell.p))};${hit ? 'box-shadow:inset 0 0 0 1.5px #5fd7a0' : ''}" title="${(cell.p * 100).toFixed(1)}%${hit ? ' · matches the real next token' : ''}">${esc(vis(cell.token))}</span>`;
    }
  }
  grid.innerHTML = html;
}

// ------------------------------------------------------------------ generation

async function generate() {
  if (S.gen) {
    S.gen.abort();
    return;
  }
  S.gen = new AbortController();
  $('gen').textContent = 'Stop';
  const out = $('gen-out');
  out.innerHTML = (S.insp?.tokens || []).map((t) => chip(t, 'prompt')).join('');
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: JSON_HEADERS,
      body: JSON.stringify({ prompt: $('prompt').value, max_tokens: 160, temperature: Number($('temp').value) }),
      signal: S.gen.signal,
    });
    if (!res.ok) {
      // 429 = other visitors are generating right now (demo mode limits how many at once).
      const msg = res.status === 429 ? 'Busy with other visitors. Try again in a moment.' : `Error ${res.status}`;
      out.insertAdjacentHTML('beforeend', `<span class="empty"> ${esc(msg)}</span>`);
      return;
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 2);
        if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
        out.insertAdjacentHTML('beforeend', chip(JSON.parse(line.slice(6))));
        out.scrollTop = out.scrollHeight;
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') console.error(e);
  } finally {
    S.gen = null;
    $('gen').textContent = 'Generate';
  }
}

// ------------------------------------------------------------------ tokenizer

async function loadMerges() {
  const d = await fetch('/api/merges').then((r) => r.json());
  S.merges = d.merges;
  const slider = $('merge-slider');
  slider.max = S.merges.length;
  slider.value = S.merges.length;
  renderMerges();
  tokenize();
}

function renderMerges() {
  const k = Number($('merge-slider').value);
  $('t-merges').textContent = `${k} / ${S.merges.length}`;
  $('merge-list').innerHTML = S.merges
    .map((m, i) => {
      const cls = i === k - 1 ? 'cur' : i < k ? 'done' : '';
      return `<span class="${cls}" title="#${i + 1} → token ${m.id}">${esc(vis(m.left))}+${esc(vis(m.right))}</span>`;
    })
    .join('');
  const list = $('merge-list');
  const cur = list.querySelector('.cur');
  if (cur) list.scrollTop = cur.offsetTop - list.offsetTop - 40; // scroll the list, not the page
}

let tokTimer = null;
function tokenize() {
  clearTimeout(tokTimer);
  tokTimer = setTimeout(async () => {
    const text = $('prompt').value || 'Once upon a time, there was a curious fox.';
    const d = await post('/api/tokenize', { text, max_merges: Number($('merge-slider').value) });
    $('tok-out').innerHTML = d.tokens.map((t) => chip(t)).join('');
    $('t-chars').textContent = d.chars;
    $('t-tokens').textContent = d.tokens.length;
  }, 60);
}

// ------------------------------------------------------------------ wiring

$('train').onclick = () => post('/api/train', { action: S.running ? 'pause' : 'start' });
$('reset').onclick = () => post('/api/train', { action: 'reset', preset: $('preset').value });
$('preset').onchange = () => post('/api/train', { action: 'reset', preset: $('preset').value });
$('gen').onclick = generate;
$('prompt').oninput = () => {
  S.query = null;
  inspect();
  tokenize();
};
$('prompt').onkeydown = (e) => {
  if (e.key === 'Enter') generate();
};
$('temp').oninput = () => {
  $('temp-out').textContent = Number($('temp').value).toFixed(1);
  inspect();
};
$('merge-slider').oninput = () => {
  renderMerges();
  tokenize();
};
window.addEventListener('resize', () => {
  drawLoss();
  renderAttention();
});
// Keep the inspector live while the model learns.
setInterval(() => {
  if (S.running && !S.gen) inspect();
}, 2000);

connectEvents();

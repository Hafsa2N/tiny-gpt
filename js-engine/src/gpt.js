// gpt.js: a GPT (decoder-only transformer) written from scratch in plain JavaScript.
//
// It is the same architecture as GPT-2, just tiny:
//
//   characters -> token + position embeddings
//              -> L x [ LayerNorm -> causal self-attention -> residual
//                       LayerNorm -> MLP (GELU)            -> residual ]
//              -> LayerNorm -> logits over the vocabulary -> softmax
//
// There is no autograd library. Every operation has a forward function and a
// hand-written backward function that applies the chain rule to it. Training
// runs forward, then the backward functions in reverse order, then AdamW.
// The layout follows Andrej Karpathy's llm.c, translated to JavaScript.
//
// Tensors are flat Float32Arrays. A (B, T, C) tensor stores element [b][t][c]
// at index (b * T + t) * C + c.

// ---------------------------------------------------------------- randomness

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rand) {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// ---------------------------------------------------------------- tokenizer

// The simplest tokenizer there is: every distinct character is one token.
class CharTokenizer {
  constructor(text) {
    this.chars = [...new Set(text)].sort();
    this.stoi = new Map(this.chars.map((c, i) => [c, i]));
  }

  get size() {
    return this.chars.length;
  }

  encode(str) {
    const ids = [];
    for (const ch of str) {
      const id = this.stoi.get(ch);
      if (id !== undefined) ids.push(id);
    }
    return Int32Array.from(ids);
  }

  decode(ids) {
    let s = '';
    for (const id of ids) s += this.chars[id];
    return s;
  }
}

// ---------------------------------------------------------------- layers
// Each pair below is one operation: its forward pass and its backward pass.
// Backward functions ADD into the gradient buffers (+=), because a value used
// in two places receives gradient from both.

// Token embedding + position embedding.
function encoderForward(out, inp, wte, wpe, B, T, C) {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const ix = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) out[o + i] = wte[ix + i] + wpe[p + i];
    }
  }
}

function encoderBackward(dwte, dwpe, dout, inp, B, T, C) {
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      const o = (b * T + t) * C;
      const ix = inp[b * T + t] * C;
      const p = t * C;
      for (let i = 0; i < C; i++) {
        dwte[ix + i] += dout[o + i];
        dwpe[p + i] += dout[o + i];
      }
    }
  }
}

// LayerNorm: normalize each vector to mean 0, variance 1, then scale and shift.
function layernormForward(out, mean, rstd, inp, weight, bias, N, C) {
  for (let n = 0; n < N; n++) {
    const x = n * C;
    let m = 0;
    for (let i = 0; i < C; i++) m += inp[x + i];
    m /= C;
    let v = 0;
    for (let i = 0; i < C; i++) {
      const d = inp[x + i] - m;
      v += d * d;
    }
    const s = 1 / Math.sqrt(v / C + 1e-5);
    for (let i = 0; i < C; i++) out[x + i] = s * (inp[x + i] - m) * weight[i] + bias[i];
    mean[n] = m;
    rstd[n] = s;
  }
}

function layernormBackward(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C) {
  for (let n = 0; n < N; n++) {
    const x = n * C;
    const m = mean[n];
    const s = rstd[n];
    let dnormMean = 0;
    let dnormNormMean = 0;
    for (let i = 0; i < C; i++) {
      const norm = (inp[x + i] - m) * s;
      const dnorm = weight[i] * dout[x + i];
      dnormMean += dnorm;
      dnormNormMean += dnorm * norm;
    }
    dnormMean /= C;
    dnormNormMean /= C;
    for (let i = 0; i < C; i++) {
      const norm = (inp[x + i] - m) * s;
      const dnorm = weight[i] * dout[x + i];
      dbias[i] += dout[x + i];
      dweight[i] += norm * dout[x + i];
      dinp[x + i] += (dnorm - dnormMean - norm * dnormNormMean) * s;
    }
  }
}

// Linear layer: out[n][o] = bias[o] + sum_i inp[n][i] * weight[o][i]
// This is where almost all the compute goes, so the loops handle four rows at
// a time: each weight is read once and used four times. The math is unchanged.
function matmulForward(out, inp, weight, bias, N, C, OC) {
  let n = 0;
  for (; n + 3 < N; n += 4) {
    const x0 = n * C, x1 = x0 + C, x2 = x1 + C, x3 = x2 + C;
    for (let o = 0; o < OC; o++) {
      const w = o * C;
      const b = bias ? bias[o] : 0;
      let v0 = b, v1 = b, v2 = b, v3 = b;
      for (let i = 0; i < C; i++) {
        const wi = weight[w + i];
        v0 += inp[x0 + i] * wi;
        v1 += inp[x1 + i] * wi;
        v2 += inp[x2 + i] * wi;
        v3 += inp[x3 + i] * wi;
      }
      out[n * OC + o] = v0;
      out[(n + 1) * OC + o] = v1;
      out[(n + 2) * OC + o] = v2;
      out[(n + 3) * OC + o] = v3;
    }
  }
  for (; n < N; n++) {
    const x = n * C;
    for (let o = 0; o < OC; o++) {
      const w = o * C;
      let v = bias ? bias[o] : 0;
      for (let i = 0; i < C; i++) v += inp[x + i] * weight[w + i];
      out[n * OC + o] = v;
    }
  }
}

function matmulBackward(dinp, dweight, dbias, dout, inp, weight, N, C, OC) {
  // dinp[n] += sum_o dout[n][o] * weight[o]   (four outputs at a time)
  for (let n = 0; n < N; n++) {
    const x = n * C;
    const y = n * OC;
    let o = 0;
    for (; o + 3 < OC; o += 4) {
      const d0 = dout[y + o], d1 = dout[y + o + 1], d2 = dout[y + o + 2], d3 = dout[y + o + 3];
      const w0 = o * C, w1 = w0 + C, w2 = w1 + C, w3 = w2 + C;
      for (let i = 0; i < C; i++) {
        dinp[x + i] += weight[w0 + i] * d0 + weight[w1 + i] * d1 + weight[w2 + i] * d2 + weight[w3 + i] * d3;
      }
    }
    for (; o < OC; o++) {
      const d = dout[y + o];
      const w = o * C;
      for (let i = 0; i < C; i++) dinp[x + i] += weight[w + i] * d;
    }
  }
  // dweight[o] += sum_n dout[n][o] * inp[n]   (four rows at a time)
  for (let o = 0; o < OC; o++) {
    const w = o * C;
    let db = 0;
    let n = 0;
    for (; n + 3 < N; n += 4) {
      const d0 = dout[n * OC + o], d1 = dout[(n + 1) * OC + o];
      const d2 = dout[(n + 2) * OC + o], d3 = dout[(n + 3) * OC + o];
      db += d0 + d1 + d2 + d3;
      const x0 = n * C, x1 = x0 + C, x2 = x1 + C, x3 = x2 + C;
      for (let i = 0; i < C; i++) {
        dweight[w + i] += inp[x0 + i] * d0 + inp[x1 + i] * d1 + inp[x2 + i] * d2 + inp[x3 + i] * d3;
      }
    }
    for (; n < N; n++) {
      const d = dout[n * OC + o];
      db += d;
      const x = n * C;
      for (let i = 0; i < C; i++) dweight[w + i] += inp[x + i] * d;
    }
    if (dbias) dbias[o] += db;
  }
}

// Causal multi-head self-attention. inp holds [query | key | value] for every
// position (width 3C). Each head compares the query at position t with the
// keys at positions 0..t (never the future), turns the scores into weights
// with softmax, and returns the weighted sum of the values.
// att[b][h][t][t2] keeps those weights, which is what the inspector draws.
function attentionForward(out, preatt, att, inp, B, T, C, NH) {
  const C3 = C * 3;
  const hs = (C / NH) | 0; // head size
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < NH; h++) {
        const q = (b * T + t) * C3 + h * hs;
        const row = ((b * NH + h) * T + t) * T;

        let maxv = -Infinity;
        for (let t2 = 0; t2 <= t; t2++) {
          const k = (b * T + t2) * C3 + h * hs + C;
          let v = 0;
          for (let i = 0; i < hs; i++) v += inp[q + i] * inp[k + i];
          v *= scale;
          if (v > maxv) maxv = v;
          preatt[row + t2] = v;
        }

        let sum = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const e = Math.exp(preatt[row + t2] - maxv);
          sum += e;
          att[row + t2] = e;
        }
        const inv = 1 / sum;
        for (let t2 = 0; t2 < T; t2++) att[row + t2] = t2 <= t ? att[row + t2] * inv : 0;

        const o = (b * T + t) * C + h * hs;
        for (let i = 0; i < hs; i++) out[o + i] = 0;
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + h * hs + 2 * C;
          const a = att[row + t2];
          for (let i = 0; i < hs; i++) out[o + i] += a * inp[v + i];
        }
      }
    }
  }
}

function attentionBackward(dinp, dpreatt, datt, dout, inp, att, B, T, C, NH) {
  const C3 = C * 3;
  const hs = (C / NH) | 0;
  const scale = 1 / Math.sqrt(hs);
  for (let b = 0; b < B; b++) {
    for (let t = 0; t < T; t++) {
      for (let h = 0; h < NH; h++) {
        const q = (b * T + t) * C3 + h * hs;
        const row = ((b * NH + h) * T + t) * T;
        const o = (b * T + t) * C + h * hs;

        // through out = sum_t2 att[t2] * value[t2]
        for (let t2 = 0; t2 <= t; t2++) {
          const v = (b * T + t2) * C3 + h * hs + 2 * C;
          const a = att[row + t2];
          let s = 0;
          for (let i = 0; i < hs; i++) {
            s += inp[v + i] * dout[o + i];
            dinp[v + i] += a * dout[o + i];
          }
          datt[row + t2] += s;
        }

        // through softmax: dpre = att * (datt - sum(att * datt))
        let dot = 0;
        for (let t2 = 0; t2 <= t; t2++) dot += att[row + t2] * datt[row + t2];
        for (let t2 = 0; t2 <= t; t2++) dpreatt[row + t2] += att[row + t2] * (datt[row + t2] - dot);

        // through score = (query . key) * scale
        for (let t2 = 0; t2 <= t; t2++) {
          const k = (b * T + t2) * C3 + h * hs + C;
          const d = dpreatt[row + t2] * scale;
          for (let i = 0; i < hs; i++) {
            dinp[q + i] += inp[k + i] * d;
            dinp[k + i] += inp[q + i] * d;
          }
        }
      }
    }
  }
}

// GELU activation (the tanh approximation GPT-2 uses).
const GELU_S = Math.sqrt(2 / Math.PI);

function geluForward(out, inp, N) {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    out[i] = 0.5 * x * (1 + Math.tanh(GELU_S * (x + 0.044715 * x * x * x)));
  }
}

function geluBackward(dinp, inp, dout, N) {
  for (let i = 0; i < N; i++) {
    const x = inp[i];
    const th = Math.tanh(GELU_S * (x + 0.044715 * x * x * x));
    const sech2 = 1 - th * th;
    const local = 0.5 * (1 + th) + x * 0.5 * sech2 * GELU_S * (1 + 3 * 0.044715 * x * x);
    dinp[i] += local * dout[i];
  }
}

// Residual connection: out = a + b. Gradient flows unchanged to both.
function residualForward(out, a, b, N) {
  for (let i = 0; i < N; i++) out[i] = a[i] + b[i];
}

function residualBackward(da, db, dout, N) {
  for (let i = 0; i < N; i++) {
    da[i] += dout[i];
    db[i] += dout[i];
  }
}

function softmaxForward(probs, logits, N, V) {
  for (let n = 0; n < N; n++) {
    const x = n * V;
    let maxv = -Infinity;
    for (let i = 0; i < V; i++) if (logits[x + i] > maxv) maxv = logits[x + i];
    let sum = 0;
    for (let i = 0; i < V; i++) {
      const e = Math.exp(logits[x + i] - maxv);
      probs[x + i] = e;
      sum += e;
    }
    for (let i = 0; i < V; i++) probs[x + i] /= sum;
  }
}

// Cross-entropy loss + softmax, backward together: d(logit) = prob - onehot.
function crossentropySoftmaxBackward(dlogits, probs, targets, dloss, N, V) {
  for (let n = 0; n < N; n++) {
    const x = n * V;
    const target = targets[n];
    for (let i = 0; i < V; i++) {
      dlogits[x + i] += (probs[x + i] - (i === target ? 1 : 0)) * dloss;
    }
  }
}

// ---------------------------------------------------------------- the model

function paramShapes({ V, T, C, L }) {
  const s = [['wte', V * C], ['wpe', T * C]];
  for (let l = 0; l < L; l++) {
    s.push(
      [`h${l}.ln1w`, C], [`h${l}.ln1b`, C],
      [`h${l}.qkvw`, 3 * C * C], [`h${l}.qkvb`, 3 * C],
      [`h${l}.attprojw`, C * C], [`h${l}.attprojb`, C],
      [`h${l}.ln2w`, C], [`h${l}.ln2b`, C],
      [`h${l}.fcw`, 4 * C * C], [`h${l}.fcb`, 4 * C],
      [`h${l}.fcprojw`, 4 * C * C], [`h${l}.fcprojb`, C],
    );
  }
  s.push(['lnfw', C], ['lnfb', C]);
  return s;
}

function actShapes({ V, C, L, NH }, B, T) {
  const N = B * T;
  const s = [['encoded', N * C]];
  for (let l = 0; l < L; l++) {
    s.push(
      [`h${l}.ln1`, N * C], [`h${l}.ln1Mean`, N], [`h${l}.ln1Rstd`, N],
      [`h${l}.qkv`, N * 3 * C], [`h${l}.atty`, N * C],
      [`h${l}.preatt`, B * NH * T * T], [`h${l}.att`, B * NH * T * T],
      [`h${l}.attproj`, N * C], [`h${l}.res2`, N * C],
      [`h${l}.ln2`, N * C], [`h${l}.ln2Mean`, N], [`h${l}.ln2Rstd`, N],
      [`h${l}.fch`, N * 4 * C], [`h${l}.fchGelu`, N * 4 * C],
      [`h${l}.fcproj`, N * C], [`h${l}.res3`, N * C],
    );
  }
  s.push(['lnf', N * C], ['lnfMean', N], ['lnfRstd', N], ['logits', N * V], ['probs', N * V]);
  return s;
}

const totalSize = (shapes) => shapes.reduce((sum, [, n]) => sum + n, 0);

// Cut one flat buffer into named views: {wte, wpe, layers: [{ln1w, ...}], ...}
function carve(shapes, buf) {
  const out = { layers: [] };
  let off = 0;
  for (const [name, n] of shapes) {
    const view = buf.subarray(off, off + n);
    off += n;
    const m = /^h(\d+)\.(.+)$/.exec(name);
    if (m) (out.layers[+m[1]] ||= {})[m[2]] = view;
    else out[name] = view;
  }
  return out;
}

class GPT {
  // cfg: V vocab size, T context length, C width, L layers, NH heads
  constructor(cfg, seed) {
    this.cfg = cfg;
    const shapes = paramShapes(cfg);
    const n = totalSize(shapes);
    this.numParams = n;
    this.params = new Float32Array(n);
    this.grads = new Float32Array(n);
    this.m = new Float32Array(n); // AdamW first moment
    this.v = new Float32Array(n); // AdamW second moment
    this.t = 0;
    this.P = carve(shapes, this.params);
    this.G = carve(shapes, this.grads);

    // GPT-2 initialization: small random weights, zero biases, LayerNorm scale 1.
    // Projections into the residual stream are scaled down by depth.
    const rand = mulberry32(seed);
    let off = 0;
    for (const [name, size] of shapes) {
      const field = name.split('.').pop();
      const view = this.params.subarray(off, off + size);
      off += size;
      if (/^ln.w$|^lnfw$/.test(field)) view.fill(1);
      else if (field.endsWith('b')) view.fill(0);
      else {
        const std = /projw$/.test(field) ? 0.02 / Math.sqrt(2 * cfg.L) : 0.02;
        for (let i = 0; i < size; i++) view[i] = randn(rand) * std;
      }
    }
  }

  // Buffers for one batch shape. Training needs gradient buffers too.
  makeActs(B, T, withGrads) {
    const shapes = actShapes(this.cfg, B, T);
    const n = totalSize(shapes);
    const abuf = new Float32Array(n);
    const acts = { B, T, a: carve(shapes, abuf) };
    if (withGrads) {
      acts.gbuf = new Float32Array(n);
      acts.g = carve(shapes, acts.gbuf);
    }
    return acts;
  }

  // Runs the model on B sequences of T tokens. Returns the mean loss when
  // targets are given. B and T may be smaller than the buffers were made for.
  forward(acts, inputs, targets, B, T) {
    const { V, C, L, NH } = this.cfg;
    const P = this.P;
    const A = acts.a;
    const N = B * T;

    encoderForward(A.encoded, inputs, P.wte, P.wpe, B, T, C);
    let res = A.encoded;
    for (let l = 0; l < L; l++) {
      const p = P.layers[l];
      const a = A.layers[l];
      layernormForward(a.ln1, a.ln1Mean, a.ln1Rstd, res, p.ln1w, p.ln1b, N, C);
      matmulForward(a.qkv, a.ln1, p.qkvw, p.qkvb, N, C, 3 * C);
      attentionForward(a.atty, a.preatt, a.att, a.qkv, B, T, C, NH);
      matmulForward(a.attproj, a.atty, p.attprojw, p.attprojb, N, C, C);
      residualForward(a.res2, res, a.attproj, N * C);
      layernormForward(a.ln2, a.ln2Mean, a.ln2Rstd, a.res2, p.ln2w, p.ln2b, N, C);
      matmulForward(a.fch, a.ln2, p.fcw, p.fcb, N, C, 4 * C);
      geluForward(a.fchGelu, a.fch, N * 4 * C);
      matmulForward(a.fcproj, a.fchGelu, p.fcprojw, p.fcprojb, N, 4 * C, C);
      residualForward(a.res3, a.res2, a.fcproj, N * C);
      res = a.res3;
    }
    layernormForward(A.lnf, A.lnfMean, A.lnfRstd, res, P.lnfw, P.lnfb, N, C);
    // Weight tying: the output layer reuses the token embedding matrix.
    matmulForward(A.logits, A.lnf, P.wte, null, N, C, V);
    softmaxForward(A.probs, A.logits, N, V);

    if (!targets) return null;
    let loss = 0;
    for (let n = 0; n < N; n++) loss -= Math.log(A.probs[n * V + targets[n]]);
    return loss / N;
  }

  // Backpropagation: the forward pass in reverse, one backward function per op.
  backward(acts, inputs, targets, B, T) {
    const { V, C, L, NH } = this.cfg;
    const P = this.P;
    const G = this.G;
    const A = acts.a;
    const D = acts.g;
    const N = B * T;
    this.grads.fill(0);
    acts.gbuf.fill(0);

    crossentropySoftmaxBackward(D.logits, A.probs, targets, 1 / N, N, V);
    matmulBackward(D.lnf, G.wte, null, D.logits, A.lnf, P.wte, N, C, V);
    let res = L ? A.layers[L - 1].res3 : A.encoded;
    let dres = L ? D.layers[L - 1].res3 : D.encoded;
    layernormBackward(dres, G.lnfw, G.lnfb, D.lnf, res, P.lnfw, A.lnfMean, A.lnfRstd, N, C);

    for (let l = L - 1; l >= 0; l--) {
      const p = P.layers[l];
      const g = G.layers[l];
      const a = A.layers[l];
      const d = D.layers[l];
      res = l ? A.layers[l - 1].res3 : A.encoded;
      dres = l ? D.layers[l - 1].res3 : D.encoded;

      residualBackward(d.res2, d.fcproj, d.res3, N * C);
      matmulBackward(d.fchGelu, g.fcprojw, g.fcprojb, d.fcproj, a.fchGelu, p.fcprojw, N, 4 * C, C);
      geluBackward(d.fch, a.fch, d.fchGelu, N * 4 * C);
      matmulBackward(d.ln2, g.fcw, g.fcb, d.fch, a.ln2, p.fcw, N, C, 4 * C);
      layernormBackward(d.res2, g.ln2w, g.ln2b, d.ln2, a.res2, p.ln2w, a.ln2Mean, a.ln2Rstd, N, C);
      residualBackward(dres, d.attproj, d.res2, N * C);
      matmulBackward(d.atty, g.attprojw, g.attprojb, d.attproj, a.atty, p.attprojw, N, C, C);
      attentionBackward(d.qkv, d.preatt, d.att, d.atty, a.qkv, a.att, B, T, C, NH);
      matmulBackward(d.ln1, g.qkvw, g.qkvb, d.qkv, a.ln1, p.qkvw, N, C, 3 * C);
      layernormBackward(dres, g.ln1w, g.ln1b, d.ln1, res, p.ln1w, a.ln1Mean, a.ln1Rstd, N, C);
    }
    encoderBackward(G.wte, G.wpe, D.encoded, inputs, B, T, C);
  }

  // Rescale all gradients if their combined length exceeds maxNorm.
  clipGradients(maxNorm) {
    let sq = 0;
    for (let i = 0; i < this.grads.length; i++) sq += this.grads[i] * this.grads[i];
    const norm = Math.sqrt(sq);
    if (norm > maxNorm) {
      const s = maxNorm / norm;
      for (let i = 0; i < this.grads.length; i++) this.grads[i] *= s;
    }
    return norm;
  }

  // AdamW: momentum + per-parameter step sizes + weight decay.
  update(lr, weightDecay = 0.01, beta1 = 0.9, beta2 = 0.99, eps = 1e-8) {
    this.t++;
    const c1 = 1 - beta1 ** this.t;
    const c2 = 1 - beta2 ** this.t;
    const { params, grads, m, v } = this;
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      m[i] = beta1 * m[i] + (1 - beta1) * g;
      v[i] = beta2 * v[i] + (1 - beta2) * g * g;
      params[i] -= lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + eps) + weightDecay * params[i]);
    }
  }
}

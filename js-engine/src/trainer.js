// trainer.js: everything around the model: batching, the training step,
// validation, text generation and the data the inspector draws.
// It has no UI code, so the worker and the Node tests can both use it.

class Trainer {
  // opts: { text, cfg: {C, L, NH, T, B}, lr, seed }
  constructor(opts) {
    this.tok = new CharTokenizer(opts.text);
    const ids = this.tok.encode(opts.text);
    const split = Math.floor(ids.length * 0.9);
    this.train = ids.subarray(0, split);
    this.val = ids.subarray(split);

    const { C, L, NH, T, B } = opts.cfg;
    this.cfg = { V: this.tok.size, T, C, L, NH };
    this.B = B;
    this.T = T;
    this.lr = opts.lr;
    this.rand = mulberry32(opts.seed);
    this.model = new GPT(this.cfg, opts.seed);
    this.acts = this.model.makeActs(B, T, true);
    this.inferActs = this.model.makeActs(1, T, false);
    this.inputs = new Int32Array(B * T);
    this.targets = new Int32Array(B * T);
    this.step = 0;
    this.warmup = 40;
  }

  // Fill inputs/targets with B random windows. The target at each position is
  // simply the next character: that is the whole training signal.
  sampleBatch(data) {
    const { B, T } = this;
    for (let b = 0; b < B; b++) {
      const start = Math.floor(this.rand() * (data.length - T - 1));
      for (let t = 0; t < T; t++) {
        this.inputs[b * T + t] = data[start + t];
        this.targets[b * T + t] = data[start + t + 1];
      }
    }
  }

  trainStep() {
    const { model, acts, B, T } = this;
    this.sampleBatch(this.train);
    const loss = model.forward(acts, this.inputs, this.targets, B, T); // 1. predict
    model.backward(acts, this.inputs, this.targets, B, T);              // 2. backprop
    model.clipGradients(1);
    this.step++;
    const lr = this.lr * Math.min(1, this.step / this.warmup);           // short warmup
    model.update(lr);                                                    // 3. AdamW step
    return loss;
  }

  valLoss(batches = 4) {
    let total = 0;
    for (let i = 0; i < batches; i++) {
      this.sampleBatch(this.val.length > this.T + 1 ? this.val : this.train);
      total += this.model.forward(this.acts, this.inputs, this.targets, this.B, this.T);
    }
    return total / batches;
  }

  // Probability of every next character after `ids` (the last T of them).
  nextProbs(ids, temperature = 1) {
    const ctx = ids.length > this.T ? ids.slice(ids.length - this.T) : ids;
    const n = ctx.length;
    const V = this.cfg.V;
    this.model.forward(this.inferActs, Int32Array.from(ctx), null, 1, n);
    const logits = this.inferActs.a.logits;
    const off = (n - 1) * V;
    const probs = new Float32Array(V);
    let max = -Infinity;
    for (let i = 0; i < V; i++) max = Math.max(max, logits[off + i] / temperature);
    let sum = 0;
    for (let i = 0; i < V; i++) {
      probs[i] = Math.exp(logits[off + i] / temperature - max);
      sum += probs[i];
    }
    for (let i = 0; i < V; i++) probs[i] /= sum;
    return probs;
  }

  sampleFrom(probs) {
    let r = this.rand();
    for (let i = 0; i < probs.length; i++) {
      r -= probs[i];
      if (r <= 0) return i;
    }
    return probs.length - 1;
  }

  startIds(prompt) {
    const ids = Array.from(this.tok.encode(prompt));
    if (!ids.length) {
      const nl = this.tok.stoi.get('\n');
      ids.push(nl !== undefined ? nl : 0);
    }
    return ids;
  }

  generate(prompt, length, temperature) {
    const ids = this.startIds(prompt);
    let out = '';
    for (let i = 0; i < length; i++) {
      const id = this.sampleFrom(this.nextProbs(ids, temperature));
      ids.push(id);
      out += this.tok.chars[id];
    }
    return out;
  }

  // Everything the inspector shows for a prompt: the tokens the model saw,
  // next-character probabilities, every head's attention map, and a 2D map of
  // the token embeddings.
  inspect(prompt, temperature) {
    const ids = Array.from(this.tok.encode(prompt)).slice(-this.T);
    const { L, NH, V } = this.cfg;
    const result = { chars: ids.map((i) => this.tok.chars[i]), vocab: this.tok.chars };
    result.embedding = this.embedding2d();
    if (!ids.length) return result;

    result.probs = this.nextProbs(ids, temperature);
    const n = ids.length;
    result.attention = [];
    for (let l = 0; l < L; l++) {
      const att = this.inferActs.a.layers[l].att;
      const heads = [];
      for (let h = 0; h < NH; h++) heads.push(att.slice(h * n * n, (h + 1) * n * n));
      result.attention.push(heads);
    }
    result.n = n;
    result.V = V;
    return result;
  }

  // Project the token embedding table (V x C) onto its top two principal
  // components, so tokens the model treats alike land near each other.
  embedding2d() {
    const { V, C } = this.cfg;
    const wte = this.model.P.wte;
    const X = new Float64Array(V * C);
    for (let c = 0; c < C; c++) {
      let mean = 0;
      for (let v = 0; v < V; v++) mean += wte[v * C + c];
      mean /= V;
      for (let v = 0; v < V; v++) X[v * C + c] = wte[v * C + c] - mean;
    }
    const comps = [];
    for (let k = 0; k < 2; k++) {
      let vec = new Float64Array(C).map((_, i) => Math.sin(i * 7.1 + k * 3.3) + 0.1);
      for (let iter = 0; iter < 60; iter++) {
        // vec <- X^T X vec, with earlier components removed
        const proj = new Float64Array(V);
        for (let v = 0; v < V; v++) {
          let s = 0;
          for (let c = 0; c < C; c++) s += X[v * C + c] * vec[c];
          proj[v] = s;
        }
        const next = new Float64Array(C);
        for (let v = 0; v < V; v++) for (let c = 0; c < C; c++) next[c] += X[v * C + c] * proj[v];
        for (const prev of comps) {
          let d = 0;
          for (let c = 0; c < C; c++) d += next[c] * prev[c];
          for (let c = 0; c < C; c++) next[c] -= d * prev[c];
        }
        let norm = 0;
        for (let c = 0; c < C; c++) norm += next[c] * next[c];
        norm = Math.sqrt(norm) || 1;
        for (let c = 0; c < C; c++) next[c] /= norm;
        vec = next;
      }
      comps.push(vec);
    }
    const points = [];
    for (let v = 0; v < V; v++) {
      const xy = comps.map((comp) => {
        let s = 0;
        for (let c = 0; c < C; c++) s += X[v * C + c] * comp[c];
        return s;
      });
      points.push(xy);
    }
    return points;
  }
}

// worker.js: runs training in a background thread so the page stays smooth.
// The page sends commands; the worker sends back progress, samples and
// inspection data.
importScripts('gpt.js', 'trainer.js');

let trainer = null;
let running = false;
let pumping = false;
let gen = null; // { ids, left, temp }
let lastSampleStep = -1;

const SAMPLE_EVERY = 100;
const VAL_EVERY = 25;

onmessage = (e) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      running = false;
      gen = null;
      trainer = new Trainer(msg);
      lastSampleStep = -1;
      postMessage({
        type: 'ready',
        vocab: trainer.tok.chars,
        cfg: trainer.cfg,
        batch: trainer.B,
        numParams: trainer.model.numParams,
        nTrain: trainer.train.length,
        nVal: trainer.val.length,
      });
      postSample();
      postMessage({ type: 'val', step: 0, loss: trainer.valLoss() });
      break;
    case 'run':
      running = msg.on;
      kick();
      break;
    case 'lr':
      if (trainer) trainer.lr = msg.lr;
      break;
    case 'inspect':
      if (!trainer) return;
      postMessage({ type: 'inspect', id: msg.id, ...trainer.inspect(msg.prompt, msg.temperature) });
      break;
    case 'generate':
      if (!trainer) return;
      gen = { ids: trainer.startIds(msg.prompt), left: msg.length, temp: msg.temperature };
      kick();
      break;
    case 'stopGenerate':
      if (gen) postMessage({ type: 'genDone' });
      gen = null;
      break;
  }
};

// Yield between work slices through a MessageChannel rather than setTimeout:
// browsers throttle timers in background tabs, which would slow training to a
// crawl whenever you switch tabs.
const channel = new MessageChannel();
channel.port1.onmessage = () => pump();
const schedule = () => channel.port2.postMessage(0);

function kick() {
  if (!pumping && trainer && (running || gen)) {
    pumping = true;
    schedule();
  }
}

function postSample() {
  if (trainer.step === lastSampleStep) return;
  lastSampleStep = trainer.step;
  postMessage({ type: 'sample', step: trainer.step, text: trainer.generate('', 160, 0.8) });
}

// Work in slices of ~50 ms, then yield so new messages (pause, inspect) get in.
function pump() {
  const start = performance.now();
  const losses = [];
  let stepTime = 0;
  while (performance.now() - start < 50) {
    if (gen) {
      const probs = trainer.nextProbs(gen.ids, gen.temp);
      const id = trainer.sampleFrom(probs);
      gen.ids.push(id);
      gen.left--;
      postMessage({ type: 'gen', text: trainer.tok.chars[id] });
      if (gen.left <= 0) {
        gen = null;
        postMessage({ type: 'genDone' });
      }
      continue;
    }
    if (!running) break;
    const t0 = performance.now();
    const loss = trainer.trainStep();
    stepTime = performance.now() - t0;
    losses.push([trainer.step, loss]);
    if (trainer.step % VAL_EVERY === 0) {
      postMessage({ type: 'val', step: trainer.step, loss: trainer.valLoss() });
    }
    if (trainer.step % SAMPLE_EVERY === 0) postSample();
  }
  if (losses.length) {
    postMessage({
      type: 'progress',
      step: trainer.step,
      losses,
      msPerStep: stepTime,
      tokensPerStep: trainer.B * trainer.T,
    });
  }
  if (running || gen) schedule();
  else pumping = false;
}

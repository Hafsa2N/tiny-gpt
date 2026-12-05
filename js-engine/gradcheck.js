// Gradient check: proves the hand-written backward pass is correct.
//
// For a sample of parameters, nudge the parameter up and down by a tiny eps,
// measure how the loss changes (a numerical derivative), and compare it with
// the gradient that backward() computed. They should agree closely.
//
// Run: node js-engine/gradcheck.js

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ctx = { Math, Float32Array, Float64Array, Int32Array, Map, Set, Array };
vm.createContext(ctx);
vm.runInContext(
  fs.readFileSync(path.join(__dirname, 'src/gpt.js'), 'utf8') + '\nthis.GPT = GPT;',
  ctx,
);
const { GPT } = ctx;

// Float64 makes the numerical derivative precise; swap the buffers in place.
function toFloat64(model) {
  for (const key of ['params', 'grads', 'm', 'v']) model[key] = Float64Array.from(model[key]);
  const shapes = vm.runInContext('paramShapes', ctx)(model.cfg);
  const carve = vm.runInContext('carve', ctx);
  model.P = carve(shapes, model.params);
  model.G = carve(shapes, model.grads);
}

const cfg = { V: 7, T: 5, C: 8, L: 2, NH: 2 };
const B = 2;
const T = 5;
const model = new GPT(cfg, 42);
toFloat64(model);
// Larger random weights so every path carries a meaningful gradient.
for (let i = 0; i < model.params.length; i++) model.params[i] += (Math.sin(i * 12.9898) * 0.3);

// Activation buffers in Float64 as well.
const aShapes = vm.runInContext('actShapes', ctx)(cfg, B, T);
const carve = vm.runInContext('carve', ctx);
const n = aShapes.reduce((s, [, k]) => s + k, 0);
const gbuf = new Float64Array(n);
const acts = { B, T, a: carve(aShapes, new Float64Array(n)), gbuf, g: carve(aShapes, gbuf) };

const inputs = Int32Array.from({ length: B * T }, (_, i) => (i * 3 + 1) % cfg.V);
const targets = Int32Array.from({ length: B * T }, (_, i) => (i * 5 + 2) % cfg.V);

model.forward(acts, inputs, targets, B, T);
model.backward(acts, inputs, targets, B, T);
const analytic = Float64Array.from(model.grads);

const eps = 1e-5;
let worst = 0;
const step = Math.max(1, Math.floor(model.params.length / 400));
let checked = 0;
for (let i = 0; i < model.params.length; i += step) {
  const orig = model.params[i];
  model.params[i] = orig + eps;
  const up = model.forward(acts, inputs, targets, B, T);
  model.params[i] = orig - eps;
  const down = model.forward(acts, inputs, targets, B, T);
  model.params[i] = orig;
  const numeric = (up - down) / (2 * eps);
  const rel = Math.abs(numeric - analytic[i]) / Math.max(1e-8, Math.abs(numeric) + Math.abs(analytic[i]));
  if (Math.abs(numeric) + Math.abs(analytic[i]) > 1e-7) worst = Math.max(worst, rel);
  checked++;
}

console.log(`checked ${checked} of ${model.params.length} parameters`);
console.log(`worst relative error: ${worst.toExponential(2)}`);
if (worst > 1e-4) {
  console.log('FAIL: backward pass does not match numerical gradients');
  process.exit(1);
}
console.log('PASS: backward pass matches numerical gradients');

# js-engine: a GPT with hand-written backprop

The same transformer as the PyTorch version, in plain JavaScript with no libraries. Every operation (embeddings, LayerNorm, causal attention, GELU, residuals, softmax with cross-entropy) has a forward function **and a hand-derived backward function** in [`src/gpt.js`](src/gpt.js). AdamW and gradient clipping are written by hand too.

- `node js-engine/gradcheck.js` compares every gradient with a numerical derivative (worst relative error 3.6e-7).
- `index.html` trains a character-level model in a Web Worker and shows attention and embeddings. Serve the folder first (`npx serve js-engine`), because browsers block workers on `file://` pages.

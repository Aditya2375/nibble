# Nibble

How do local LLM runtimes shrink weights to 4.5 bits each, and what does that cost? Five block-quantization formats (Q8_0, Q5_0, Q4_1, Q4_0 and a Q4_K-style super-block format), written from their published layouts, measured on synthetic weight tensors, plus a GGUF header writer and reader. **No model files, no network access, zero runtime dependencies, runs in the browser.**

**Live:** https://aditya2375.github.io/nibble/

![status](https://github.com/Aditya2375/nibble/actions/workflows/ci.yml/badge.svg)

## What this is

[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, Copyright (c) 2023-2026 The ggml authors) runs models stored as GGUF files whose weights are quantized in small blocks. Nibble is an original, small study of those block formats. It does not use llama.cpp's code, is not affiliated with it, and measures weight error on synthetic tensors, not model quality.

- **Formats.** `docs/quant.js`: f16, q8_0 (34 bytes per 32 weights, 8.5 bits per weight), q5_0 (22 B, 5.5), q4_1 (20 B, 5.0), q4_0 (18 B, 4.5), q4_K (144 B per 256, 4.5) and a wrong baseline, one 4-bit scale for a whole tensor (4.0). Byte sizes follow the block structs in llama.cpp's `ggml-common.h`. Rounding rules are the plain ones; llama.cpp's real quantizers search for better scales, so its q4_K is likely better than this one. The bit order inside a block is mine: **a tensor written here is not readable by llama.cpp.**
- **GGUF.** `docs/gguf.js`: writer and reader for the container in ggml's `gguf.md` (magic, version 3, counts, metadata, tensor infos, alignment padding), tested by round trip and against malformed input.
- **Tensors.** `docs/gen.js`, 64 rows by 1,024 columns from fixed seeds. Dev: gaussian, heavy-tailed, outlier columns. Held-out: row scales, a sparse mix, an offset mean (like a norm layer's gains).
- **Scores.** Relative error: the root of the summed squared error over the root of the summed squared weights. SQNR in dB. Matrix-vector product error with random inputs, with and without q8_0-quantized inputs.

## Run it

Needs Node 20 or newer.

```bash
git clone https://github.com/Aditya2375/nibble && cd nibble
make test            # unit, parity locks, static checks
make serve           # http://localhost:8000
npm ci --ignore-scripts && npx playwright install chromium && make browser-test   # optional browser E2E
```

```js
import * as E from "./docs/eval.js";
const s = E.score("outlier", "q4_0");   // outlier-column tensor, q4_0
console.log(s.bpw, (s.nrmse * 100).toFixed(2) + "%", s.sqnr.toFixed(2));   // 4.5 14.79% 16.60
```

## Results

Computed by `docs/eval.js`, locked in `tests/parity.mjs`, and recomputed live on the Results tab (a browser test compares every table to the Node numbers).

### Read this first: what is by construction

More bits per weight means less error, and smaller blocks mean less error. A huge outlier next to ordinary weights breaks any scheme that sets the scale from the largest element. The tables show how large each effect is on these tensors and which formats beat which at the same size. Tensors are synthetic and error is in weight space.

### 1. Every format on every tensor

| Set | Tensor | Format | Bits per weight | Relative error | SQNR dB |
|---|---|---|---|---|---|
| Dev | gaussian | f16 | 16 | 0.02% | 73.65 |
| Dev | gaussian | q8_0 | 8.5 | 0.54% | 45.4 |
| Dev | gaussian | q5_0 | 5.5 | 4.27% | 27.39 |
| Dev | gaussian | q4_1 | 5 | 7.85% | 22.1 |
| Dev | gaussian | q4_K | 4.5 | 7.86% | 22.09 |
| Dev | gaussian | q4_0 | 4.5 | 8.63% | 21.28 |
| Dev | gaussian | q4_tensor | 4 | 15.45% | 16.22 |
| Dev | heavy | f16 | 16 | 0.02% | 73.34 |
| Dev | heavy | q8_0 | 8.5 | 0.87% | 41.19 |
| Dev | heavy | q5_0 | 5.5 | 6.61% | 23.59 |
| Dev | heavy | q4_1 | 5 | 10.13% | 19.89 |
| Dev | heavy | q4_K | 4.5 | 10.19% | 19.84 |
| Dev | heavy | q4_0 | 4.5 | 12.78% | 17.87 |
| Dev | heavy | q4_tensor | 4 | 84.32% | 1.48 |
| Dev | outlier | f16 | 16 | 0.02% | 73.74 |
| Dev | outlier | q8_0 | 8.5 | 1.14% | 38.9 |
| Dev | outlier | q5_0 | 5.5 | 8.78% | 21.13 |
| Dev | outlier | q4_1 | 5 | 11.11% | 19.08 |
| Dev | outlier | q4_K | 4.5 | 11.19% | 19.03 |
| Dev | outlier | q4_0 | 4.5 | 14.79% | 16.6 |
| Dev | outlier | q4_tensor | 4 | 45.53% | 6.83 |
| Held-out | rowscale | f16 | 16 | 0.02% | 73.44 |
| Held-out | rowscale | q8_0 | 8.5 | 0.54% | 45.36 |
| Held-out | rowscale | q5_0 | 5.5 | 4.29% | 27.35 |
| Held-out | rowscale | q4_1 | 5 | 7.91% | 22.04 |
| Held-out | rowscale | q4_K | 4.5 | 7.92% | 22.03 |
| Held-out | rowscale | q4_0 | 4.5 | 8.73% | 21.18 |
| Held-out | rowscale | q4_tensor | 4 | 42.43% | 7.45 |
| Held-out | sparse | f16 | 16 | 0.02% | 73.71 |
| Held-out | sparse | q8_0 | 8.5 | 0.63% | 43.97 |
| Held-out | sparse | q5_0 | 5.5 | 4.91% | 26.19 |
| Held-out | sparse | q4_1 | 5 | 8.99% | 20.92 |
| Held-out | sparse | q4_K | 4.5 | 9.01% | 20.9 |
| Held-out | sparse | q4_0 | 4.5 | 8.78% | 21.13 |
| Held-out | sparse | q4_tensor | 4 | 15.73% | 16.07 |
| Held-out | offset | f16 | 16 | 0.02% | 73.06 |
| Held-out | offset | q8_0 | 8.5 | 0.27% | 51.44 |
| Held-out | offset | q5_0 | 5.5 | 2.13% | 33.43 |
| Held-out | offset | q4_1 | 5 | 0.78% | 42.18 |
| Held-out | offset | q4_K | 4.5 | 2.28% | 32.86 |
| Held-out | offset | q4_0 | 4.5 | 4.28% | 27.36 |
| Held-out | offset | q4_tensor | 4 | 5.06% | 25.92 |

Against the gaussian tensor, q4_0 loses 3.4 dB of SQNR on the heavy-tailed tensor and 4.7 dB on the outlier tensor; q8_0 loses 4.2 and 6.4 dB.

### 2. The two 4.5-bit formats side by side

| Tensor | q4_0 error | q4_K error | q4_K / q4_0 | q4_1 error (5.0 bits) |
|---|---|---|---|---|
| gaussian | 8.63% | 7.86% | 0.91 | 7.85% |
| heavy | 12.78% | 10.19% | 0.8 | 10.13% |
| outlier | 14.79% | 11.19% | 0.76 | 11.11% |
| rowscale | 8.73% | 7.92% | 0.91 | 7.91% |
| sparse | 8.78% | 9.01% | 1.03 | 8.99% |
| offset | 4.28% | 2.28% | 0.53 | 0.78% |

q4_K costs the same 4.5 bits as q4_0 and is better on five of six tensors. On the sparse tensor it is about 3% worse. On the offset tensor q4_1 is far better than both: as I read the layout, q4_K's minimum is stored as an unsigned 6-bit multiple of a positive factor, so a sub-block of all-positive weights still spends part of its range on zero. I did not check whether llama.cpp's quantizer behaves the same.

### 3. Outlier columns (1% of columns scaled up)

| Outlier size | Format | Error, all weights | Error, ordinary weights only |
|---|---|---|---|
| 1 | q8_0 | 0.53% | 0.53% |
| 1 | q4_0 | 8.58% | 8.58% |
| 1 | q4_1 | 7.81% | 7.81% |
| 1 | q4_K | 7.83% | 7.83% |
| 1 | q4_tensor | 16.88% | 16.89% |
| 4 | q8_0 | 0.64% | 0.69% |
| 4 | q4_0 | 10.27% | 11.03% |
| 4 | q4_1 | 8.51% | 9.16% |
| 4 | q4_K | 8.54% | 9.18% |
| 4 | q4_tensor | 40.1% | 43.01% |
| 16 | q8_0 | 1.08% | 2.05% |
| 16 | q4_0 | 15.4% | 29.03% |
| 16 | q4_1 | 10.8% | 20.42% |
| 16 | q4_K | 10.85% | 20.52% |
| 16 | q4_tensor | 53.32% | 99.52% |
| 64 | q8_0 | 1.23% | 8% |
| 64 | q4_0 | 7.4% | 46.83% |
| 64 | q4_1 | 11.59% | 75.34% |
| 64 | q4_K | 11.63% | 75.58% |
| 64 | q4_tensor | 18.6% | 100% |

Total error is measured against total energy, so a huge outlier inflates the denominator: q4_0's total error falls from 15.4% at x16 to 7.4% at x64 while the damage to ordinary weights rises from 29% to 47%. The last column drops the outlier columns and is the one that matters. The mechanism is checked in a unit test: in a block with one huge element, q4_0 rounds every other weight to zero, and q4_1's coarse grid is no better than zeroing them.

### 4. Block size (symmetric 4-bit)

| Tensor | Block size | Bits per weight | Relative error |
|---|---|---|---|
| gaussian | 8 | 6 | 6.41% |
| gaussian | 16 | 5 | 7.6% |
| gaussian | 32 | 4.5 | 8.63% |
| gaussian | 64 | 4.25 | 9.53% |
| gaussian | 128 | 4.125 | 10.31% |
| gaussian | 256 | 4.063 | 11.1% |
| gaussian | whole tensor | 4 | 15.45% |
| outlier | 8 | 6 | 7.49% |
| outlier | 16 | 5 | 10.53% |
| outlier | 32 | 4.5 | 14.79% |
| outlier | 64 | 4.25 | 20.91% |
| outlier | 128 | 4.125 | 27.92% |
| outlier | 256 | 4.063 | 34.39% |
| outlier | whole tensor | 4 | 45.53% |

Halving the block size costs more bits each time and buys less error; with outliers the gain is larger.

### 5. Error of a matrix-vector product

| Tensor | Weights | Weights only | Weights and q8_0 activations |
|---|---|---|---|
| gaussian | q8_0 | 0.5% | 0.69% |
| gaussian | q4_K | 7.26% | 7.3% |
| gaussian | q4_0 | 8.52% | 8.54% |
| heavy | q8_0 | 0.85% | 1.04% |
| heavy | q4_K | 10.02% | 10.03% |
| heavy | q4_0 | 12.1% | 12.09% |
| outlier | q8_0 | 1.16% | 1.28% |
| outlier | q4_K | 11.31% | 11.34% |
| outlier | q4_0 | 15.71% | 15.72% |
| rowscale | q8_0 | 0.51% | 0.78% |
| rowscale | q4_K | 7.34% | 7.44% |
| rowscale | q4_0 | 6.95% | 7.03% |
| sparse | q8_0 | 0.6% | 0.8% |
| sparse | q4_K | 9.15% | 9.16% |
| sparse | q4_0 | 8.29% | 8.27% |
| offset | q8_0 | 0.47% | 0.88% |
| offset | q4_K | 4.05% | 4.16% |
| offset | q4_0 | 7.75% | 7.77% |

Quantizing the input to q8_0 as well changes the product error by under half a point.

### 6. q4_K against q4_0 on ten seeds

| Tensor | Lowest ratio | Median | Highest |
|---|---|---|---|
| gaussian | 0.91 | 0.91 | 0.92 |
| heavy | 0.77 | 0.79 | 0.86 |
| outlier | 0.73 | 0.78 | 0.84 |
| rowscale | 0.9 | 0.92 | 0.92 |
| sparse | 1.02 | 1.03 | 1.04 |
| offset | 0.53 | 0.53 | 0.54 |

A ratio below 1 means q4_K has less error. The sparse tensor is above 1 on every seed.

## Known limits

- Synthetic tensors drawn from a weak linear congruential generator; one tensor per family in each table plus ten seeds for table 6. Not real weights, so nothing here predicts perplexity.
- No importance weighting, no per-layer format mixing, no GPU kernels, no speed or memory-bandwidth measurement.
- This project's quantizers are the plain ones and its q4_K is a simplification; absolute errors for llama.cpp's own quantizers will differ.
- The payload bit order is not llama.cpp's, so the GGUF files are structurally valid containers with payloads that llama.cpp would misread.

## Process notes

- Tensor families were defined before the first run and not changed. No format was tuned on the held-out tensors.
- The first outlier table used total error only and showed q4_0 improving at x64 outliers. I added the ordinary-weights column and the explanation after seeing that, and locked the artifact in a parity test.
- q4_K beating q4_0 was expected. The sparse loss and the offset result were not known in advance.
- The tables above are generated from the same code as the parity locks, and the quickstart above was run.

## Layout

```
docs/     site: index.html, app.js, quant.js (formats), gguf.js (container), gen.js (tensors), eval.js (tables), rng.js, style.css
tests/    unit.mjs, parity.mjs, web.mjs, browser.mjs
```

## License

MIT, see `LICENSE`. Inspired by llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors). Nibble uses none of its code. All data is synthetic.


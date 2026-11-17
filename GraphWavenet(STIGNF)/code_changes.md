# code_changes.md: GraphWavenet(STIGNF)

**Date:** 16 November 2026
**Starting point:** `GraphWavenet(DGCRN)/` from github.com/BlessingBanda/Graph-Wavenet-Implementation, commit `952db22` ("Finish the previous merge").
**New folder:** `GraphWavenet(STIGNF)/`. It began as an exact copy of `GraphWavenet(DGCRN)/`, and the copy was committed before any edit, so `git diff` against that commit shows every change. Your other folders are untouched.

How to find the edits: every new or changed line in an existing file carries a comment that starts with `# --- STIGNF:`. Lines your DGCRN version already marked `# --- NEW:` or `# --- CHANGED:` are yours and were left as they were.

The rule followed throughout: **with default arguments, the code behaves exactly like `GraphWavenet(DGCRN)`**. This was checked: section 4 shows four Graph WaveNet configurations giving identical outputs and parameter counts before and after the changes.

---

## 1. Summary

| File | Status | In one line |
| --- | --- | --- |
| `model_stignf.py` | **new** | Full STIGNF model built from the paper's equations, plus the non-linear adaptive graph class shared with `model.py`. |
| `model.py` | modified | `gwnet` can now build its adaptive graph with STIGNF's non-linear formula (`adptype='nonlinear'`). |
| `engine.py` | modified | `build_model()` builds either model; `trainer.predict()` hides the input differences; optional AdamW. |
| `train.py` | modified | New flags for STIGNF, the adaptive formula, LR schedule, early stopping; peak-GPU-memory print. |
| `test.py` | modified | Rebuilds any model `train.py` can build (it could not load `--dynamicadj` checkpoints before); can test on a chosen file such as the weekend subset. |
| `util.py` | modified | New `load_se()` reads node2vec embeddings. |
| `generate_se.py` | **new** | node2vec spatial embeddings for STIGNF. |
| `generate_matched_shift_data.py` | **new** | Matched weekday/weekend shift splits (IJCNN protocol) and an optional float32 standard split. |
| `test_stignf_codebase.py` | **new** | 32 automatic checks: data scripts, Graph WaveNet unchanged, STIGNF modules, no leakage. |
| `README.md` | filled in | It was empty in the DGCRN folder; now a how-to-run guide. |
| `code_changes.md`, `learning_notes.md` | **new** | This log and the learning guide. |
| `generate_training_data.py`, `generate_shift_data.py`, `.gitignore` | unchanged | `generate_shift_data.py` is the SACAIR split; the IJCNN protocol uses the new script instead. |

---

## 2. Change log, file by file

### 2.1 `model_stignf.py` (new, about 400 lines)

Built from Yin and Xia (IJCNN 2025) because no official code exists. Classes, in the order data meets them:

| Class | Paper | What it does |
| --- | --- | --- |
| `STEmbedding` | Sec. IV.A, Fig. 2d | node2vec vectors (fixed) + one-hot day-of-week (7) and time-of-day (288), each through a small MLP, added together. |
| `NonLinearAdaptiveGraph` | Eq. 5-6 | `softmax(ReLU(tanh(V1 A1) tanh(V2 A2)^T))`. Also imported by `model.py`. |
| `TCNN` | Eq. 3 | Two time-only convolutions with different kernel sizes, GeLU then Dropout + Tanh; keeps the sequence length. |
| `AGCN` | Eq. 4, 7 | `(A_adp H W) * P + H`. |
| `DynamicGraph` | Eq. 9-10 | Two per-sample graphs (`H . mu` and `H_sum H_sum^T`) fused by `FC(2 -> 1)` and softmax. |
| `DGCN` | Eq. 8, 11 | `(A_dyn H W) * P + H`, with `A_dyn` rebuilt from its own input. |
| `STIGCN` | Eq. 3-15, Fig. 2b | TCNN, AGCN and DGCN, the STILS interaction (Eq. 12-14), fusion FC (Eq. 15). |
| `TransformAttention` | Eq. 16-17, Fig. 2c | Each future step attends over the historical steps (multi-head). |
| `STIGNF` | Fig. 2a | Input FC, STE, encoder blocks, transform attention, decoder blocks, output FC. |

Interface choice: `STIGNF.forward(x, ycov)` takes Graph WaveNet's tensor layout `(B, C, N, T)` and returns Graph WaveNet's output layout `(B, Q, N, 1)`. That lets `engine.py`, `train.py` and `test.py` handle both models the same way. `ycov` holds only the calendar channels of the future steps, never their speeds (a test checks this, section 4).

### 2.2 `model.py` (modified)

1. **Import.** `from model_stignf import NonLinearAdaptiveGraph`, so both models use one definition of STIGNF's adaptive graph.
2. **`gwnet.__init__` signature.** It has two new keyword arguments with defaults: `adptype='linear'` and `adp_dim=10`.
3. **Adaptive-graph setup (the `if gcn_bool and addaptadj:` block), restructured:**
   - `if supports is None: self.supports = []` moved out of the two branches, where it was written twice. Same behaviour.
   - The hard-coded `10` became `adp_dim`. Its default is 10, so it is unchanged.
   - `adptype == 'nonlinear'` creates `self.adp_graph = NonLinearAdaptiveGraph(...)` instead of `nodevec1/nodevec2`. With SVD initialisation (no `--randomadj`), the SVD factors seed `V1` and `V2`; `A1` and `A2` stay random.
   - `self.supports_len += 1` is now written once after the branches, where before it appeared once inside each branch.
   - The order of random-number calls is unchanged, so the same seed gives the same initial weights as before (verified).
4. **New method `adaptive_adj()`** returns the current N x N adaptive matrix for either formula.
5. **`forward()`** calls `self.adaptive_adj()` where the linear formula used to be written inline.

Parameter cost of the new option: exactly 2 x D x D = 200 extra parameters at D = 10 (`A1` and `A2`).

### 2.3 `engine.py` (modified)

1. **New function `build_model(...)`.** It returns either `gwnet` (all your existing arguments, plus `adptype` and `adp_dim`) or `STIGNF`. `trainer` and `test.py` both call it.
2. **`trainer.__init__`** has new keyword arguments with defaults: `adptype`, `adp_dim`, `model_type='gwnet'`, `stignf_kwargs=None`, `optimizer='adam'`. `optimizer='adamw'` selects AdamW, which the STIGNF paper uses.
3. **New method `trainer.predict(input, ycov=None)`.** Graph WaveNet pads one step on the left, as `train()` and `eval()` did before, and ignores `ycov`. STIGNF gets no padding and receives `ycov`.
4. **`train()` and `eval()`** take an optional `ycov` and call `predict()`. Loss, clipping, metrics and the scaler are unchanged.
5. **`eval()`** now runs inside `torch.no_grad()`. The numbers are identical; it only saves memory and time.

### 2.4 `train.py` (modified)

1. **New flags** (all defaults keep the old behaviour): `--model`, `--adptype`, `--adp_dim`, `--se_path`, `--d_model`, `--num_heads`, `--enc_layers`, `--dec_layers`, `--tcnn_kernels`, `--steps_per_day`, `--no_dow`, `--optimizer`, `--lr_milestones`, `--lr_gamma`, `--patience`.
2. **STIGNF settings** are collected in `stignf_kwargs`. The node2vec file is read with `util.load_se`.
3. **Prints the number of trainable parameters** at start-up.
4. **New helper `to_model_inputs(x, y)`.** It replaces the four repeated "Tensor, to(device), transpose" lines in the training, validation and test loops:
   - Graph WaveNet gets `x[:, :in_dim]`, so data made with `--dow` (3 channels) also works for it. With 2-channel data this is identical to before.
   - STIGNF gets all channels plus `ycov = y[:, 1:]`, the time-of-day and day-of-week of the future steps.
5. **Learning-rate schedule** (`--lr_milestones 30 70 90 --lr_gamma 0.1`): `MultiStepLR`, stepped once per epoch, with the new rate printed. It is off by default. The old commented-out schedule lines were left in place.
6. **Early stopping** (`--patience 15`): stops when the validation loss has not gone down for that many epochs. It is off by default. The best-validation checkpoint is still the one tested, exactly as before.
7. **Test loop.** It calls `engine.predict(testx, testycov)` instead of `engine.model(testx)`. For Graph WaveNet the result is identical, because the model pads to its receptive field either way. `preds.squeeze()` became `preds.squeeze(1)`, which gives the same result but does not break when the last batch has size 1. `engine.model.eval()` is now explicit (the model was already in eval mode after the last validation pass).
8. **Cost measurements** for the comparison in notes item A7: the time to predict the whole test set is printed (after a CUDA synchronise), and peak GPU memory is printed at the end when running on CUDA. Training time per epoch and validation inference time were already printed.

### 2.5 `test.py` (modified)

1. **Builds the model through `engine.build_model`** with the same flags as `train.py`: `--model`, `--adptype`, `--adp_dim`, `--dynamicadj`, plus the STIGNF flags. Before, it always built a plain `gwnet` without `dynamicadj`, so checkpoints from the dynamic variant could not be loaded.
2. **`torch.load(..., map_location=device)`** so a GPU checkpoint can be tested on a CPU.
3. **`--test_file`** evaluates any `.npz`, for example `test_weekend.npz`, normalised with the training scaler of `--data`.
4. **The heat map** uses `model.adaptive_adj()` (Graph WaveNet) or `model.adaptive_graph()` (STIGNF), and is skipped when the model has no adaptive graph. Before, it always read `nodevec1/nodevec2` and crashed otherwise.
5. Graph WaveNet still receives the unpadded input (the model pads itself), and only the first `--in_dim` channels.

### 2.6 `util.py` (modified)

New function `load_se(se_path, num_nodes=None)`. It reads the word2vec text format (first line "N D", then "index v1 ... vD") into an `(N, D)` float32 array ordered by node index. It checks that every node is present and that N matches `--num_nodes`. Nothing else in `util.py` changed.

### 2.7 `generate_se.py` (new)

This script builds node2vec embeddings from `adj_mx.pkl`, so their order always matches the data. It uses biased random walks (p = 2, q = 1, 100 walks of length 80 per node, directed, weighted), then skip-gram with gensim (64 dimensions, window 10, 1000 epochs). These are GMAN's settings. It needs `gensim`, imported inside the script only. One deliberate difference from GMAN's script: GMAN writes every node pair, including zero-weight pairs, to its edge list, which makes `q` have no effect. Here only real edges count.

### 2.8 `generate_matched_shift_data.py` (new)

This script implements the matched-horizon protocol of draft Section III.C and the size-matched reference condition from the supervisor notes (A2):
- **Windowing.** 12 + 12 steps, stride 1, exactly as `generate_training_data.py`; a check confirms identical windows.
- **Split.** Chronological 70/10/20 with the same rounding as `generate_training_data.py`, so the test period is the standard one.
- **Labels.** Each window is labelled by its 24 rows: weekday, weekend, or crossing. Crossing windows are dropped. `--holidays` and `--holiday_mode` cover public holidays.
- **Output.** `S/` (weekday-only train and validation) and `R/` (random all-day sample of the same size, `--seed`). Both get identical `test.npz` (weekday + weekend), `test_weekday.npz` and `test_weekend.npz`. `split_summary.json` records all counts and dates.
- **`--write_standard`** also writes the ordinary split (all windows) as float32. It is identical to `generate_training_data.py` up to float precision, and needs far less memory.

---

## 3. STIGNF implementation choices

These are the places where the paper is silent or contradicts itself. Each one is marked `IMPLEMENTATION CHOICE` in `model_stignf.py`.

| # | The paper | What the code does | Why | Change it with |
| --- | --- | --- | --- | --- |
| 1 | TCNN uses "different kernel sizes of two Conv2d" and "Padding"; no sizes given | k1 = 3, k2 = 2; pad (k1-1)+(k2-1) steps once, split across both ends | Eq. 7, 11 and 15 need TCNN to keep the length T | `--tcnn_kernels` |
| 2 | Shape of the shared parameter P is "D x N x T"; no initial value | One P of shape (T, N, D) per block, initialised to ones | Ones make Eq. 7 and 11 start as plain residual sums | code |
| 3 | Eq. 14 applies "AGCN(TCNN(.))" again | Reuses the same AGCN and DGCN layers; one new TCNN per branch | Fig. 2b arrows (3) point back into the same AGCN and DGCN boxes; STILS has its own TCNN box | code |
| 4 | Eq. 9 uses "H" | The dynamic graph is rebuilt from the input of each DGCN call, including the second pass | DGCN is a layer; its graph depends on what it receives | code |
| 5 | A1, A2 "randomly initialized" | Xavier-uniform | N(0,1) would saturate tanh(V A) | code |
| 6 | Eq. 5 calls the embedding size D, and D = 64 is the hidden size | `adp_dim` = d_model (64) in full STIGNF; 10 in the Graph WaveNet backbone | Same letter in the paper; 10 matches Graph WaveNet for the controlled comparison | `--adp_dim` |
| 7 | One adaptive graph or one per block? | One per model, built once per forward pass and shared by all blocks | Graph WaveNet does the same; Eq. 5 defines one set of embeddings | code |
| 8 | Eq. 16 takes Q from STE_P and K from STE_Q | Q from STE_Q (future), K from STE_P (history), V from the encoder output | The paper's own text, Fig. 2c and GMAN all say future steps attend over history; with P = Q = 12 the printed version would run but compute the wrong thing | code |
| 9 | Eq. 17 has no FC; the text says heads are "fused through a fully connected layer" | GeLU(FC(concat heads)) | Follows the text | code |
| 10 | How STE enters the encoder and decoder (Fig. 2a arrows only) | Added to each block's input: H = H + STIGCN(H + STE) | Fig. 2a shows STE feeding both stacks and a residual around STIGCN | code |
| 11 | Number of STIGCN blocks not given | 1 encoder + 1 decoder | Fig. 2a draws one of each | `--enc_layers`, `--dec_layers` |
| 12 | Input/output "Fully-Connected Layer", STE "MLP"; depths not given | Two-layer Linear-GeLU-Linear for input, output, SE and TE | GMAN, on which STE and TA are modelled, uses two-layer FCs | code |
| 13 | node2vec settings not given | GMAN's: p = 2, q = 1, 100 walks of 80, 64 dims, window 10, 1000 epochs | STIGNF's STE follows GMAN | `generate_se.py` flags |
| 14 | Dropout rate and weight decay not given | `--dropout` (default 0.3) in every TCNN; `--weight_decay` (default 1e-4) | Shared defaults of this codebase | flags |
| 15 | Eq. 4 and 8 show no bias | `W` without bias | Follows the equations | code |

---

## 4. Verification

The checks ran on CPU (PyTorch 2.15, pandas 2.3.3, Python 3.13) with the real METR-LA and PEMS-BAY files. Rerun them with `python test_stignf_codebase.py --se <SE file>` from inside the folder. **32 of 32 checks passed:**

- **Windowing.** `generate_matched_shift_data.py` produces exactly the windows of `generate_training_data.py`. The standard split written with `--write_standard` equals `generate_training_data.py --dow` on a 3,000-row extract (all three splits, x and y).
- **Graph WaveNet regression.** With the same seed, the new `model.py` and your DGCRN `model.py` give **identical outputs and parameter counts** for distance-only (288,876 parameters), adaptive-only (276,632), distance + adaptive with SVD initialisation (309,400) and the dynamic hypernetwork (278,342).
- **Non-linear adaptive graph in Graph WaveNet.** Rows sum to 1, all four parameter tensors receive gradients, and it adds exactly 200 parameters.
- **STIGNF modules.** TCNN keeps the length T for kernels (3,2), (2,3), (5,3) and (2,2). Both graphs are row-stochastic, and the dynamic graph differs between samples. Shapes are correct throughout. Every one of the 891,911 parameters (METR-LA) receives a gradient, and there is no NaN or Inf.
- **No leakage.** Replacing the future speeds in `y` changes nothing in STIGNF's prediction. Changing the history or the future day of week does change it.
- **End-to-end runs.** A 640-window extract of METR-LA, 2 epochs, CPU, using `train.py` then `test.py`:

| Configuration | Parameters | Val. MAE epoch 1 -> 2 |
| --- | --- | --- |
| A_dist | 288,876 | 5.99 -> 4.65 |
| A_lin | 276,632 | 5.71 -> 4.53 |
| A_nl | 276,832 | 5.62 -> 4.60 |
| A_dyn (hypernetwork) | 278,342 | 5.49 -> 4.59 |
| STIGNF (D = 64, AdamW) | 891,911 | 6.30 -> 5.27 |

These runs only show that the code trains, saves, reloads and tests. They say nothing about final accuracy. `test.py` reloaded the STIGNF, A_nl and A_dyn checkpoints, including `--test_file test_weekend.npz`. A schedule run showed the learning rate dropping 0.5 -> 0.05 -> 0.005 at the milestones. A patience run printed the early-stopping message when the validation loss stalled.

**Data facts checked on the files:**
- METR-LA: 34,272 steps, 1 Mar 2012 00:00 to **27 Jun 2012** 23:55, contiguous; 207 sensors; 8.11% zero readings.
- PEMS-BAY: 52,116 steps, 1 Jan 2017 00:00 to 30 Jun 2017 23:55, local time, with one 65-minute gap at the 12 March 2017 daylight-saving change; 325 sensors; 0.003% zeros.
- Distance graphs: 1,515 and 2,369 directed edges besides the self-loops. In both files, the column order equals the order in the adjacency pickle.

---

## 5. Things in the existing code worth knowing (not changed)

1. **The dynamic hypernetwork needs the distance graph.** `DynamicGraphGenerator` builds its filter `DF` with a graph convolution over `self.supports`. So `--dynamicadj` must run with the distance supports loaded (not `--aptonly`), or it crashes on `None`. Your A_dyn variant therefore uses the distance graph inside its generator, and without `--gcn_bool` it also has the parallel 1x1 `residual_convs` path. The paper should describe it that way.
2. **Graph WaveNet never uses its last layer's graph convolution.** The prediction is built only from the skip connections, and the last layer's output after `gconv` and `bn` goes nowhere. Those parameters (3,104 + 64 for A_lin, 5,152 + 64 for A_dist) and the unused `residual_convs` (8,448 when `--gcn_bool` is on) are counted in the totals but never trained.
3. **Graph WaveNet's `nconv` multiplies by the transpose.** `einsum('ncvl,vw->ncwl')` computes `A^T X`, whereas STIGNF's code (and the usual GCN formula) computes `A X`. For learned graphs this makes no practical difference, but it matters if the paper writes the propagation as `P X`.
4. **BatchNorm statistics move even at learning rate 0.** Validation loss still changes slightly between epochs, because the running means are updated in training mode.
5. **`generate_training_data.py`'s overwrite prompt does not exit.** `exit` is missing its parentheses, so answering "n" still overwrites.
6. **`generate_shift_data.py` (SACAIR)** splits validation windows at random from overlapping weekday windows (leakage between train and validation). Its weekend test spans the whole dataset. This is the design Reviewer 3 criticised; use `generate_matched_shift_data.py` for IJCNN.

---

## 6. Not done yet

- **Equal number of supports for every variant** (notes item A5). Not implemented, pending the supervisors' decision.
- **Spatial-embedding files.** Not included; run `generate_se.py`, or use the DL-Traff-Graph files (README).
- **Full-length training, GPU timing and a reproduction of STIGNF's published PeMS04 numbers.** Not done. PeMS04 is not part of this study, and only CPU was available here.
- **Diebold-Mariano / bootstrap / TOST analysis script** (notes B2-B4). Not written.

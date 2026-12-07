# Changes (GraphWavenet_IJCNN, built from the GraphWavenet folder)

All six models of the study now run from this one folder, with one `train.py`, one data
pipeline and one evaluation. Defaults are unchanged: `id`, `dist` and `lin` give
bit-identical weights, outputs, losses, test metrics and per-window errors to the code that
produced the first 60 runs (checked, see "Verification").

## Update 2 (7 Dec 2026): `nl`, `dyn`, `dynnp` and STIGNF

### Why
- **One codebase.** `nl`, `dyn` and STIGNF lived in the `GraphWavenet(DGCRN)` and
  `GraphWavenet(STIGNF)` folders, which had an older `train.py` (no per-window errors, no
  cost file, LR schedule and early stopping off by default) and a different data pipeline
  (`generate_matched_shift_data.py`: sample-based split, random R subsample, holidays counted
  as weekend). Runs from there would not be comparable with `id`/`dist`/`lin`.
- **Dual transitions for every variant** (Section III-B). `nl` and `dyn` used one matrix.
- **An isolated dynamic graph.** The old `dyn` added the dynamic graph convolution *on top of*
  another path (the distance-graph convolution with `--gcn_bool`: 319,558 parameters, or a 1x1
  non-graph convolution without it: 278,342), so it never tested the dynamic graph alone.
- **A no-prior control for `dyn`.** `dyn`'s hypernetwork convolves over A_dist, so it sees
  road-network information that `lin` and `nl` do not. `dynnp` removes it.

### What changed

| File | Change | Why |
|---|---|---|
| `model.py` | `adptype='nonlinear'` builds A_nl with STIGNF's `NonLinearAdaptiveGraph` (imported from `model_stignf.py`, one shared definition) | `nl` variant (Eq. 3) |
| `model.py` | `dual_adaptive` now also applies to A_nl: [A_nl, A_nl^T/rowsum] | Dual P_f/P_b for every variant |
| `model.py` | New `DynamicGraphGenerator` (hypernetwork): mean window speed, mean time of day and mean first-layer TCN output per sensor -> 2-step diffusion convolution over the prior graph -> DF -> A_dyn = softmax(ReLU((DF*E_src)(DF*E_tgt)^T)) | Your design (Section III-B item 5), kept as it was |
| `model.py` | With `dynamicadj`, the main graph layers use **only** [A_dyn, A_dyn^T/rowsum] through a new `batched_gcn` that has exactly the same weight shapes as `gcn`; the loaded supports become the hypernetwork's prior and are not used anywhere else | Isolates the dynamic graph; dual transitions; same capacity as `dist` plus the hypernetwork |
| `model.py` | A_dyn is built once, from layer 0's TCN output, and shared by all 8 layers | "a single window-conditioned adjacency matrix shared across all backbone layers" |
| `model.py` | The hypernetwork averages over the 12 real input steps only | The old code averaged 13 steps including the zero padding column, which biased the mean speed by 1/13 |
| `model.py` | Prior chosen by `--adjtype`: `doubletransition` (A_dist) for `dyn`, `doubleidentity` (I_N) for `dynnp` | Same parameter count for both; only the prior differs |
| `model_stignf.py` | **New**, copied unchanged from `GraphWavenet(STIGNF)` | Full STIGNF reference model; its 15 implementation choices are documented in that folder's `code_changes.md` |
| `engine.py` | `build_model()` builds either Graph WaveNet or STIGNF; `trainer.predict()` hides their input differences; `optimizer='adamw'` option | STIGNF's paper trains with AdamW and needs future calendar features |
| `train.py` | New flags: `--adptype`, `--dynamicadj`, `--model`, `--optimizer`, `--se_path`, `--d_model`, `--num_heads`, `--enc_layers`, `--dec_layers`, `--tcnn_kernels`, `--steps_per_day`, `--no_dow`; `--milestones none` = constant learning rate | New variants and STIGNF's recipe |
| `train.py` | `to_inputs()`: Graph WaveNet gets the first `in_dim` channels (all of them for 2-channel data, so nothing changes); STIGNF gets every input channel plus `ycov` = the future steps' time of day [and day of week], never their speeds | STIGNF's transform attention needs future calendar features; leakage checked |
| `util.py` | New `load_se()`, copied from the STIGNF folder | Reads STIGNF's node2vec spatial embeddings |
| `generate_se.py` | **New**, copied unchanged | Builds the node2vec files (needs `pip install gensim`) |
| `prepare_regimes.py` | `--dow` adds a day-of-week channel (0 = Monday) and writes `<NAME>-ref-dow` / `-shift-dow`; windows identical | Only STIGNF-with-day-of-week needs it |
| `run_experiments.sh` | Knows all 8 variants, their flags and recipes; STIGNF epochs set separately (150); `stignfdow` runs on Reference only; checks for `-dow` data and SE files before starting | One script for everything; finished runs are skipped |

### The eight variants

| Variant | Graph in the main layers | Hypernetwork prior | Recipe | Regimes | Params METR / BAY |
|---|---|---|---|---|---|
| `id` | [I, I] | - | GWN | R, S | 288,876 / 288,876 |
| `dist` | [P_f, P_b] of A_dist | - | GWN | R, S | 288,876 / 288,876 |
| `lin` | [A_lin, A_lin^T norm.] | - | GWN | R, S | 293,016 / 295,376 |
| `nl` | [A_nl, A_nl^T norm.] | - | GWN | R, S | 293,216 / 295,576 |
| `dyn` | [A_dyn, A_dyn^T norm.] | A_dist | GWN | R, S | 294,726 / 297,086 |
| `dynnp` | [A_dyn, A_dyn^T norm.] | I_N | GWN | R, S | 294,726 / 297,086 |
| `stignf` | STIGNF (own graphs) | - | STIGNF | R, S, no day-of-week | 891,463 / 1,269,063 |
| `stignfdow` | STIGNF (own graphs) | - | STIGNF | R only, with day-of-week | 891,911 / 1,269,511 |

GWN recipe: Adam, lr 0.001 decayed 0.1x at 30/70/90, batch 64, up to 100 epochs.
STIGNF recipe (its paper): AdamW, lr 0.001 constant, batch 16, up to 150 epochs.
Shared by all: masked MAE loss, weight decay 1e-4, gradient clipping 5, dropout 0.3,
early stopping with patience 15 on validation MAE, best checkpoint tested, same data, seeds
and evaluation.

The six backbone variants span 288,876 to 297,086 parameters, a 2.84% spread (paper: within 3%).
STIGNF's size grows with the number of sensors (its P tensors are T x N x D), so it is
about 891k on METR-LA and about 1.27M on PEMS-BAY.

### Verification (all passed)
- `id`, `dist`, `lin`, N = 207 and 325: old and new `model.py` give identical weights and outputs.
- One epoch of `lin` with the old and new `train.py`: identical `history.csv`, `metrics.csv`
  and all 13,502 per-window errors.
- `prepare_regimes.py` reproduces the existing data exactly; `--dow` windows are identical and
  the day-of-week channel matches every timestamp.
- `nl`, `dyn`, `dynnp`: every parameter receives a gradient (except Graph WaveNet's unused
  last-layer graph convolution, which is unused in every variant); A_nl and A_dyn rows sum to
  1; A_dyn differs between samples; `dyn` and `dynnp` with identical weights give different
  outputs, so the prior is used.
- STIGNF: future speeds never reach the model (replacing them changes nothing); history and
  future calendar do change the output; every parameter receives a gradient.
- End to end: every new variant trains, saves, tests on all three subsets and writes all
  output files through `run_experiments.sh`.

### Not verified
- The STIGNF paper itself (IEEE, paywalled). The code follows the equations as transcribed in
  `GraphWavenet(STIGNF)/learning_notes.md` and `code_changes.md`; a line-by-line check against
  the PDF is still to do.

## Update 1 (3 Dec 2026)

| File | Change | Paper section |
|---|---|---|
| `prepare_regimes.py` (new) | Matched R/S regimes: day-aligned chronological 70/10/20 split, pruning of regime transitions, US federal holidays and non-consecutive timestamps, size-matched stratified R subsample, shared `test` / `test_wkday` / `test_wkend` | III-C, III-D |
| `train.py` | MultiStepLR (0.1x at 30/70/90), early stopping (patience 15, val MAE), best checkpoint only, evaluation on all three test subsets, per-window masked MAE for DM tests, cost logging | III-C1, III-C2, III-D |
| `model.py` | `dual_adaptive`: A and A^T/rowsum(A^T) (Eq. 7) | III-B |
| `util.py` | `doubleidentity`: I_N as both P_f and P_b | III-B |
| `engine.py` | passes `dual_adaptive`; validation under `torch.no_grad()` | - |
| `run_experiments.sh` (new) | Runs every seed x dataset x regime x variant into `experiments/<variant>/{garage,logs,timing}` | - |

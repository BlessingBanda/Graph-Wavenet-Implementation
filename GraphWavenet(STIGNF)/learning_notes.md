# Learning notes: the GraphWavenet(STIGNF) codebase, from zero

These notes assume you know nothing yet. Read them in order the first time: each part uses words from the parts before it. Code is referred to as `file.py -> ClassName.method()`. Numbers in brackets like (Eq. 6) are equation numbers in the STIGNF paper.

**Contents**
- Part 0. The problem in one picture
- Part 1. The ideas you need (vocabulary)
- Part 2. The map: which file does what, and who calls whom
- Part 3. The data pipeline, step by step
- Part 4. `train.py`: the conductor
- Part 5. `engine.py`: the coach
- Part 6. `util.py`: the toolbox
- Part 7. `model.py`: Graph WaveNet in depth
- Part 8. `model_stignf.py`: STIGNF in depth
- Part 9. One training step, start to finish
- Part 10. Running the study
- Part 11. Exercises to learn by doing
- Part 12. Glossary

---

## Part 0. The problem in one picture

Hundreds of sensors sit on highways. Every 5 minutes each one reports the average speed of the cars passing it.

```
time  ->   07:00  07:05  07:10  ...  07:55 | 08:00  08:05 ... 08:55
sensor 1    61     60     58    ...   41   |   ?      ?   ...   ?
sensor 2    65     64     64    ...   63   |   ?      ?   ...   ?
...                                        |
sensor 207  55     52     47    ...   30   |   ?      ?   ...   ?
            <------ the last hour, known ---->  <---- next hour, to predict ---->
                    (12 readings)                       (12 readings)
```

The job: given the last 12 readings of every sensor, predict the next 12 readings of every sensor.

Why a graph? Traffic moves along roads. A jam at sensor 5 now often shows up at sensor 9 a few minutes later. A graph records which sensors influence which, so the model can "ask the neighbours". The whole research question of the paper is **how to build that graph**:
- from road distances (fixed);
- learned once from data (adaptive);
- learned with an extra non-linear step (STIGNF);
- or rebuilt for every input window (dynamic).

---

## Part 1. The ideas you need (vocabulary)

### 1.1 Tensors and shapes
A **tensor** is a box of numbers with several directions (axes), like a spreadsheet with extra dimensions. Its **shape** lists how long each axis is. In this code you will mostly see four axes:

| Letter | Meaning | Typical value |
| --- | --- | --- |
| B | batch: how many examples are processed together | 64 |
| T | time steps | 12 |
| N | nodes, i.e. sensors | 207 (METR-LA) or 325 (PEMS-BAY) |
| C or D | channels or features: numbers stored per sensor per time step | 2 (speed, time of day), 32, 64 |

So a tensor of shape `(64, 12, 207, 2)` holds, for 64 examples, 12 time steps, 207 sensors, 2 numbers each. **Graph WaveNet's code puts channels second: `(B, C, N, T)`. STIGNF's code puts them last: `(B, T, N, D)`.** Much of the code is just moving axes around with `transpose` or `permute`, so it is worth tracking shapes.

### 1.2 Batch
Instead of learning from one example at a time, the model looks at a **batch** (for example 64 windows), averages the error, and updates once. This is faster and more stable.

### 1.3 Graph, adjacency matrix
A **graph** is a set of **nodes** (sensors) joined by **edges** (influence). The **adjacency matrix** A is an N x N table: `A[i, j]` is how strongly node i and node j are connected, and 0 means not connected. METR-LA's distance graph has 1,515 edges between different sensors, plus each sensor connected to itself.

When every row of a matrix sums to 1, the matrix is **row-normalised** (also called "row-stochastic"). Each row then works like a set of percentages: "sensor i listens 40% to itself, 35% to sensor 8, 25% to sensor 20".

### 1.4 Graph convolution: "ask your neighbours"
A **graph convolution** replaces each sensor's features by a weighted average of its neighbours' features (weights from A), then mixes the channels with a learnable weight matrix W:

```
new features of sensor i = W x ( sum over j of A[i, j] x features of sensor j )
```

Doing it twice reaches neighbours of neighbours (2 hops). Graph WaveNet calls the number of hops the **diffusion steps K** (K = 2).

### 1.5 Temporal convolution: "look at nearby moments"
A **temporal convolution** slides a small window along the time axis and mixes a few neighbouring time steps. **Kernel size** = how many steps it looks at. **Dilation** = how far apart those steps are: with dilation 2, it looks at t and t-2 and skips t-1. Graph WaveNet's version is **causal**: it only looks backwards.

### 1.6 Linear layer and the 1x1 convolution
A **linear layer** computes `output = input x W + b`. **W** (the weights) and **b** (the bias) are the numbers learned in training. A **1x1 convolution** is the same linear layer applied separately at every sensor and every time step. Graph WaveNet uses 1x1 convolutions to change the number of channels.

### 1.7 Activation functions
Without them, stacking layers would just be one big linear layer.
- **ReLU(x)** = max(0, x): keeps positives, zeros negatives.
- **tanh(x)** squashes any number into (-1, 1).
- **sigmoid(x)** squashes into (0, 1). It works like a "gate" that lets a fraction through.
- **GeLU** is a smooth version of ReLU (used by STIGNF).
- **softmax** turns a row of numbers into positive values that sum to 1. For example, [2, 1, 0] becomes [0.67, 0.24, 0.09]. Applied to each row of a score matrix, it produces a row-normalised adjacency matrix.

### 1.8 Embedding
An **embedding** is a learned list of numbers that describes something. A "node embedding" of size 10 gives each sensor 10 numbers. The model adjusts them during training until sensors that behave alike have similar numbers. A "time embedding" does the same for times of day.

### 1.9 Residual and skip connections
- A **residual connection** adds a layer's input back to its output: `out = x + layer(x)`. The layer only has to learn the change, which makes deep networks train well.
- A **skip connection** in Graph WaveNet sends each layer's intermediate result straight to the end of the network, where they are all added up.

### 1.10 Training words
- **Loss**: one number saying how wrong the predictions are. Here it is the **MAE**, the mean absolute error, in mph.
- **Gradient**: for every weight, which direction makes the loss smaller. PyTorch computes all gradients with `loss.backward()`.
- **Optimizer** (Adam, AdamW): uses the gradients to update the weights. `optimizer.step()` does the update.
- **Learning rate**: how big each update is (0.001 here).
- **Weight decay**: gently pulls weights towards 0 to avoid overfitting.
- **Gradient clipping**: if the gradients are huge, they are scaled down (to norm 5 here) so one bad batch cannot wreck the model.
- **Epoch**: one full pass over the training data.
- **Validation set**: data not trained on, used after each epoch to choose the best version of the model. **Test set**: data used only at the very end, to report results.
- **Checkpoint**: the saved weights (`.pth` file).
- **Early stopping**: stop when the validation loss has not improved for a while.
- **Dropout**: during training, randomly zeroes some numbers, so the model cannot rely on any single one.
- **Batch normalisation**: rescales the numbers inside the network to a stable range. It keeps running averages for use at test time.
- **`model.train()` / `model.eval()`**: switch dropout and batch normalisation between training behaviour and test behaviour.

### 1.11 Normalisation (z-score) and the scaler
Speeds are around 0 to 70 mph. Networks learn better with numbers around 0, so inputs are rescaled: `x_norm = (x - mean) / std`. The mean and standard deviation come **from the training data only**. The model predicts in these normalised units, and `scaler.inverse_transform` turns the predictions back into mph before computing the error.

### 1.12 Masked metrics
In METR-LA, a reading of exactly 0 means "missing" (8.11% of all readings). The **masked** loss and metrics ignore those positions, so the model is never scored against fake zeros.

---

## Part 2. The map: which file does what, and who calls whom

```
                RAW DATA                        DATA SCRIPTS (run once)                    SAVED DATA
   data/metr-la.h5 (speeds) ----+--> generate_training_data.py  -------> data/METR-LA/{train,val,test}.npz
                                 \-> generate_matched_shift_data.py ----> data/METR-LA-SHIFT/{S,R}/...npz
   data/sensor_graph/adj_mx.pkl ---> generate_se.py --------------------> data/sensor_graph/SE_METR-LA.txt
          (distance graph)                                                  (only STIGNF needs this)

                                TRAINING AND TESTING
   train.py  --uses-->  util.py    (load_adj, load_dataset, load_se, masked metrics)
       |
       +-----uses-->  engine.py  (build_model, trainer: one training / validation step)
                         |
                         +--> model.py         (gwnet = Graph WaveNet + graph options)
                         |        |
                         |        +-- imports NonLinearAdaptiveGraph from model_stignf.py
                         +--> model_stignf.py  (STIGNF and all its parts)

   test.py   --uses-->  util.py, engine.build_model, model.py, model_stignf.py
   test_stignf_codebase.py --> checks everything above (and compares with ../GraphWavenet(DGCRN)/model.py)
```

| File | Its job in one sentence | Main contents | Called by |
| --- | --- | --- | --- |
| `generate_training_data.py` | Cut the raw series into (input, target) windows and split them 70/10/20. | `generate_graph_seq2seq_io_data()`, `generate_train_val_test()` | you, once |
| `generate_matched_shift_data.py` | Same windows, but labelled weekday/weekend for the shift experiment. | `build_features()`, `main()` | you, once |
| `generate_se.py` | Learn one 64-number vector per sensor from the road graph (node2vec). | `node2vec_walks()`, `main()` | you, once (STIGNF only) |
| `util.py` | Small reusable tools. | `DataLoader`, `StandardScaler`, `load_adj`, `load_dataset`, `load_se`, `masked_mae/mse/rmse/mape`, `metric` | train.py, test.py, engine.py |
| `engine.py` | Build a model and run one training or evaluation step on one batch. | `build_model()`, `trainer` (`predict`, `train`, `eval`) | train.py (and test.py uses `build_model`) |
| `model.py` | Graph WaveNet, with switchable graph construction. | `nconv`, `linear`, `gcn`, `batched_nconv`, `batched_gcn`, `DynamicGraphGenerator`, `gwnet` | engine.py |
| `model_stignf.py` | STIGNF, written from the paper. | `NonLinearAdaptiveGraph`, `DynamicGraph`, `TCNN`, `AGCN`, `DGCN`, `STIGCN`, `STEmbedding`, `TransformAttention`, `STIGNF` | engine.py, model.py |
| `train.py` | The main program: train, validate each epoch, keep the best, test it. | `main()`, `to_model_inputs()` | you |
| `test.py` | Load a saved checkpoint and test it (optionally on the weekend subset). | `main()` | you |

**The one fact that ties the two models together:** `model.py` imports `NonLinearAdaptiveGraph` from `model_stignf.py`. When you run Graph WaveNet with `--adptype nonlinear`, it builds its graph with exactly the same code that the full STIGNF model uses.

---

## Part 3. The data pipeline, step by step

### 3.1 The raw file
`metr-la.h5` holds one table: 34,272 rows (one per 5 minutes, 1 March 2012 00:00 to 27 June 2012 23:55) and 207 columns (one per sensor). Each cell is a speed in mph. `pems-bay.h5` has 52,116 rows (1 January to 30 June 2017) and 325 columns.

### 3.2 Adding features (`generate_*` scripts)
For every row and sensor, the scripts store up to three numbers (channels):
1. **speed**;
2. **time of day** as a fraction of the day, for example 08:00 becomes 480/1440 = 0.333;
3. **day of week** (only with `--dow`): 0 = Monday, ..., 6 = Sunday.

Result: an array of shape `(rows, N, C)`.

### 3.3 Cutting windows
Each example (a "window") takes 24 consecutive rows: 12 inputs and the 12 that follow.

```
rows:   t-11 ... t   |   t+1 ... t+12
        x (input)        y (target)
```

The very first METR-LA window has inputs from Thursday 1 March 2012 00:00 to 00:55 and targets from 01:00 to 01:55. Then the window slides by one row (stride 1), so neighbouring windows overlap in 23 of their 24 rows. METR-LA gives 34,272 - 23 = 34,249 windows. Shapes: `x` and `y` are `(windows, 12, N, C)`.

### 3.4 Splitting
- **Standard** (`generate_training_data.py`): the first 70% of windows are for training, the next 10% for validation, the last 20% for testing, in time order. METR-LA gives 23,974 / 3,425 / 6,850.
- **Matched shift** (`generate_matched_shift_data.py`): the same 70/10/20 periods. Every window is then labelled by its 24 rows:
  - **weekday**: all 24 rows fall Monday to Friday;
  - **weekend**: all 24 rows fall on Saturday or Sunday;
  - **crossing**: the window straddles midnight between the two; it is dropped.

  Then:
  - folder `S/`: train and validate on weekday windows only;
  - folder `R/`: a random set of weekday and weekend windows, exactly as many as in S;
  - both folders: `test.npz`, `test_weekday.npz` and `test_weekend.npz`, all from the test period.

| METR-LA (no holiday rule) | Train | Val | Test weekday | Test weekend |
| --- | --- | --- | --- | --- |
| windows | 16,786 (S and R) | 2,227 | 5,053 | 1,659 (6 days) |

Why both S and R? Comparing S and R on the same weekend windows, with the same amount of training data, measures only the effect of "never having seen a weekend". `split_summary.json` stores every count and date.

### 3.5 Saving and loading
The scripts save `.npz` files (compressed numpy archives) holding `x`, `y` and the offsets. Then `util.py -> load_dataset(folder, ...)`:
1. reads `train.npz`, `val.npz` and `test.npz`;
2. builds a `StandardScaler` from the **training inputs' speed channel only**;
3. normalises the speed channel (channel 0) of every `x`. The time channels and `y` are left alone: `y` stays in mph because it is the answer;
4. wraps each split in a `DataLoader`, which hands out batches. Its `shuffle()` mixes the training windows each epoch. It also repeats the last window to fill the last batch, and the test code trims the extra predictions off.

### 3.6 The graph files
`util.py -> load_adj(path, adjtype)` reads `adj_mx.pkl`, which holds the sensor IDs, an ID-to-row lookup and the N x N distance-based matrix. It then turns the matrix into what the model will use:
- `doubletransition` produces two matrices: **P_f** = A with each row divided by its row sum (forward), and **P_b**, the same for A transposed (backward). Traffic influence travels both downstream and upstream.
- `identity` produces the N x N identity matrix, so each sensor is connected only to itself (the "no graph" control).
- The other options (`transition`, `symnadj`, `scalap`, `normlap`) are not used in this study.

### 3.7 The spatial embedding (STIGNF only)
`generate_se.py` runs node2vec: random walks along the distance graph, then word2vec on the walks, as if each walk were a sentence and each sensor a word. Sensors that often appear near each other in walks end up with similar 64-number vectors. `util.py -> load_se()` reads them into a `(N, 64)` array, where row i is sensor i (the same order as `adj_mx.pkl`).

---

## Part 4. `train.py`: the conductor

`train.py` is the program you run. It does not contain any model maths. It calls other files in the right order. Step by step:

1. **Read the flags** (`argparse`). Every `--something` on the command line becomes `args.something`. The defaults reproduce the old behaviour.
2. **Seeds.** `torch.manual_seed(args.seed)` and friends make the random numbers repeatable.
3. **Load the graph.** `util.load_adj(args.adjdata, args.adjtype)` returns the matrices, which become torch tensors called `supports`.
4. **Load the data.** `util.load_dataset(args.data, ...)` gives the loaders and the `scaler`.
5. **Pick the graph setup.**
   - `adjinit = supports[0]` unless `--randomadj` (used to start the adaptive graph from the distance graph).
   - `supports = None` if `--aptonly` (use only the learned graph).
6. **STIGNF settings.** If `--model stignf`, read the SE file and collect STIGNF's options in `stignf_kwargs`.
7. **Build the trainer.** `engine.trainer(...)` builds the model through `engine.build_model()` and creates the optimizer. It prints the number of trainable parameters.
8. **Optional learning-rate schedule** (`--lr_milestones 30 70 90`).
9. **The epoch loop** (`for i in range(1, args.epochs + 1)`):
   - **Training pass.** For every batch, `to_model_inputs(x, y)` turns the numpy batch into tensors. Then `engine.train(...)` does one update and returns the loss, MAPE and RMSE.
   - **Validation pass.** The same, but with `engine.eval(...)`, which makes no update.
   - **Logging and saving.** It prints the averages and saves a checkpoint named like `garage/metr_epoch_7_2.95.pth`, where 2.95 is the validation MAE.
   - **Scheduler and early stopping**, if switched on.
10. **Pick the best epoch** (lowest validation MAE) and load its checkpoint.
11. **Test.** It predicts every test window and computes MAE, MAPE and RMSE for each of the 12 horizons (5, 10, ..., 60 minutes ahead), then the average. It saves the best weights as `..._exp1_best_<loss>.pth`.

**`to_model_inputs(x, y)`**, the small helper that adapts batches to each model:

```
x numpy (B, 12, N, C)  --transpose(1,3)-->  (B, C, N, 12)
Graph WaveNet: input = x[:, :in_dim]      (speed, time of day)
STIGNF:        input = x (all channels),  ycov = y[:, 1:]  (future time of day, day of week)
target       = y[:, 0]  (future speeds, in mph)
```

---

## Part 5. `engine.py`: the coach

- **`build_model(model_type, ...)`** returns `gwnet(...)` or `STIGNF(...)`. Both `train.py` (through `trainer`) and `test.py` use it, so a checkpoint is always rebuilt with the exact architecture it was trained with.
- **`trainer.__init__`** builds the model, moves it to the device (`cuda:0` or `cpu`), and creates the optimizer: Adam by default, AdamW with `--optimizer adamw`. It also sets the loss to `util.masked_mae` and the clipping threshold to 5.
- **`trainer.predict(input, ycov)`** is the single entry point to the model:
  - Graph WaveNet: pad one zero time step on the left (12 to 13 steps, see Part 7), then `model(input)`;
  - STIGNF: `model(input, ycov)`.
- **`trainer.train(input, real_val, ycov)`**, one learning step:
  1. `model.train()`;
  2. `optimizer.zero_grad()` clears the previous gradients;
  3. `output = predict(...)`, shape `(B, 12, N, 1)`, then transposed to `(B, 1, N, 12)`;
  4. `predict = scaler.inverse_transform(output)` turns the output back into mph;
  5. `loss = masked_mae(predict, real, 0.0)`, ignoring zeros in `real`;
  6. `loss.backward()` computes the gradients;
  7. `clip_grad_norm_(..., 5)`;
  8. `optimizer.step()` updates the weights;
  9. it returns the loss, MAPE and RMSE.
- **`trainer.eval(...)`** is the same without steps 2, 6, 7 and 8, inside `torch.no_grad()`.

---

## Part 6. `util.py`: the toolbox

| Function / class | What it does |
| --- | --- |
| `DataLoader` | Holds `xs, ys`; `shuffle()`; `get_iterator()` yields batches. |
| `StandardScaler` | `transform` = (x - mean) / std; `inverse_transform` = x * std + mean. |
| `asym_adj(adj)` | Row-normalise: divide each row by its sum (the transition matrix). |
| `load_adj(path, adjtype)` | Read the pickle and return the list of matrices (Part 3.6). |
| `load_dataset(dir, ...)` | Read the npz files, build the scaler, normalise x, and return the loaders (Part 3.5). |
| `load_se(path, N)` | Read the node2vec file into `(N, 64)`, checking that every node is present. |
| `masked_mae / masked_mse / masked_rmse / masked_mape` | Errors that skip positions where the true value is 0. |
| `metric(pred, real)` | Returns masked (MAE, MAPE, RMSE) for reporting. |

How the mask works: `mask = (labels != 0)`, divided by its mean so the average stays fair. Errors at masked positions are multiplied by 0.

---

## Part 7. `model.py`: Graph WaveNet in depth

### 7.1 The big picture

```
input (B, 2, N, 13)                 2 channels: speed, time of day; 13 steps after padding
  |
start_conv (1x1): 2 -> 32 channels
  |
  +--> layer 0 --> layer 1 --> ... --> layer 7       (8 layers = 4 blocks x 2)
  |        |           |                  |
  |      skip0       skip1              skip7        each skip: 1x1 conv 32 -> 256 channels
  |        \___________\______ + ________/
  |                            |
  |                   ReLU -> end_conv_1 (256 -> 512) -> ReLU -> end_conv_2 (512 -> 12)
  |                            |
output (B, 12, N, 1)   the 12 output CHANNELS are the 12 horizons (5 ... 60 minutes ahead)
```

Inside each layer:

```
x --+--> filter conv (dilated, kernel 2) -> tanh ----+
    |                                                 * (multiply) = gated output g
    +--> gate conv   (dilated, kernel 2) -> sigmoid -+
                                                      |
            g --> skip conv (1x1) --> added to the running "skip" sum
            g --> graph convolution (gcn) over the supports --> + x (residual) --> batch norm --> next layer
```

The tanh/sigmoid pair is a **gated temporal convolution**: tanh proposes a value, and sigmoid decides how much of it passes.

### 7.2 Why 13 input steps, and where time goes
The dilations are 1, 2, 1, 2, 1, 2, 1, 2 (the counter resets every block). A kernel-2 convolution with dilation d shortens the sequence by d steps. So the time length goes:

```
13 -> 12 -> 10 -> 9 -> 7 -> 6 -> 4 -> 3 -> 1
```

13 is the **receptive field**: the smallest input that ends with exactly one time step, which then carries everything the model knows. That is why 12 inputs are padded with one zero at the start (`engine.predict`, or inside `gwnet.forward`). It is also why the 12 future steps come out as 12 channels at the end, not along a time axis.

### 7.3 The small classes
- **`nconv`**: `einsum('ncvl,vw->ncwl', x, A)`. For every sample, channel and time step, it mixes the sensors with matrix A. Careful: as written it computes A transposed times x (output node w collects `A[v, w]` from every v). The STIGNF code uses the usual A times x. For learned graphs this does not matter; for the paper's equations it is worth knowing.
- **`linear`**: a 1x1 `Conv2d`, i.e. a linear layer applied at every sensor and time step.
- **`gcn`** (graph convolution with K = 2 hops). For each support A it computes `A x` (1 hop) and `A(A x)` (2 hops). It then concatenates `[x, hops of support 1, hops of support 2, ...]` along the channels, mixes them with a 1x1 conv (`mlp`), and applies dropout. The number of input channels to `mlp` is `(2 x number_of_supports + 1) x 32`, so **more supports means more parameters**.
- **`batched_nconv`, `batched_gcn`** (your SACAIR additions): the same, but the matrix has a batch axis `(B, N, N)`, a different graph for each sample.
- **`DynamicGraphGenerator`** (your SACAIR hypernetwork): see 7.6.

### 7.4 `gwnet.__init__`: what gets built
1. Lists of layers: `filter_convs`, `gate_convs`, `residual_convs`, `skip_convs`, `bn`, `gconv` (8 of each).
2. `start_conv` (2 -> 32 channels).
3. `supports_len` = how many matrices each `gcn` will receive:
   - 2 for `doubletransition`, 1 for `identity`, 0 for `--aptonly`;
   - +1 if an adaptive graph is added.
4. **Adaptive graph** (if `gcn_bool` and `addaptadj`). Two possibilities, chosen with `adptype`:
   - `'linear'` (Graph WaveNet): `nodevec1` (N x 10) and `nodevec2` (10 x N). Graph = `softmax(ReLU(nodevec1 @ nodevec2))`.
   - `'nonlinear'` (STIGNF): `self.adp_graph = NonLinearAdaptiveGraph(N, 10)`. Graph = `softmax(ReLU(tanh(V1 A1) tanh(V2 A2)^T))`.
   - Without `--randomadj`, both start from an SVD of the distance graph. That is a way of finding the 10 "most important directions" of the matrix and using them as starting embeddings.
5. **Dynamic graph** (if `dynamicadj`): `self.dyn_graph_gen` and 8 `batched_gcn` layers.
6. End convolutions; `receptive_field` = 13.

### 7.5 `gwnet.adaptive_adj()` and `gwnet.forward()`
- `adaptive_adj()` returns the current N x N adaptive matrix with whichever formula `adptype` chose. `forward()` and `test.py`'s heat map both call it.
- `forward(input)`:
  1. pad to 13 steps if needed;
  2. `start_conv`;
  3. build the adaptive graph **once** (shared by all 8 layers);
  4. loop over the 8 layers (7.1). At layer 0 the dynamic graph, if switched on, is built from the first layer's output;
  5. sum of skips, then ReLU, end convolutions, output.

**A quirk to know:** the prediction is built only from the skip connections. The output of the last layer's graph convolution (layer 7) never reaches it, so those parameters (3,104 with one support, 5,152 with two, plus 64 in its batch norm) never learn. The 1x1 `residual_convs` are also unused whenever `--gcn_bool` is on (8,448 parameters). They still appear in the parameter count.

### 7.6 Your SACAIR dynamic hypernetwork (`--dynamicadj`)
`DynamicGraphGenerator.forward(X_raw, H_layer1, supports)`:
1. For every sensor, average over time:
   - the raw speed (`V_agg`);
   - the raw time of day (`T_agg`);
   - the 32 hidden channels after layer 0 (`H_proxy`).

   That gives `I`, with 34 numbers per sensor.
2. `DF = static_gconv(I, supports)`: a graph convolution over the **distance** supports. It turns those 34 numbers into 10 "filter" numbers per sensor and sample.
3. Each sensor's two learned embeddings (`E_src`, `E_tgt`, each N x 10) are multiplied element by element with `DF`. That makes them sample-specific.
4. `DA = softmax(ReLU(E_src_dyn E_tgt_dyn^T))`: one N x N graph per sample.

`batched_gcn` then uses DA in every layer, and its output is **added** to whatever the normal path computed. Two consequences:
- `--dynamicadj` needs the distance supports loaded (do not use `--aptonly` with it), because step 2 uses them.
- The A_dyn variant (`--adjtype doubletransition --dynamicadj`, without `--gcn_bool`) is "1x1 residual conv + dynamic graph conv". Its generator also sees the distance graph.

### 7.7 Choosing the graph with flags

```
--gcn_bool on?
 |-- no  --> 1x1 conv only (no graph)   [+ dynamic graph conv if --dynamicadj]   = A_dyn
 '-- yes --> supports come from --adjtype (unless --aptonly)
               --adjtype identity          (no --addaptadj)                       = A_I
               --adjtype doubletransition  (no --addaptadj)                       = A_dist
               --addaptadj --aptonly --randomadj                                  = A_lin
               --addaptadj --aptonly --randomadj --adptype nonlinear              = A_nl
               --addaptadj (no --aptonly)  = distance + adaptive (Graph WaveNet's best setting)
```

Parameter counts on METR-LA: A_I 272,492; A_dist 288,876; A_lin 276,632; A_nl 276,832; A_dyn 278,342. On PEMS-BAY, only the variants with per-sensor embeddings change: A_lin 278,992; A_nl 279,192; A_dyn 280,702. The differences come mostly from the number of supports (Part 7.3).

---

## Part 8. `model_stignf.py`: STIGNF in depth

STIGNF has an **encoder**, which reads the past, a **transform attention** step, which moves information from past steps to future steps, and a **decoder**, which refines the future. It is helped by an **embedding of space and time**.

```
speed (B,12,N,1) --input_fc--> H (B,12,N,64)
time features ------STEmbedding-----> STE_P (B,12,N,64)  history
                                      STE_Q (B,12,N,64)  future
adaptive graph (N,N) built once
ENCODER:   H = H + STIGCN(H + STE_P)
TRANSFORM ATTENTION(H, STE_P, STE_Q) --> H (B,12,N,64)   now indexed by FUTURE steps
DECODER:   H = H + STIGCN(H + STE_Q)
output_fc --> (B,12,N,1)   (same layout as Graph WaveNet's output)
```

Inside the file everything is `(B, T, N, D)`, with D = 64 channels.

### 8.1 `STEmbedding`: "where" and "when"
- **Where (spatial):** the node2vec vectors (N x 64) are stored as a fixed buffer (not trained) and passed through a small MLP (Linear, GeLU, Linear).
- **When (temporal):** for each of the 24 time steps (12 past + 12 future):
  - day of week as a one-hot vector of length 7. Wednesday is index 2, so it becomes [0, 0, 1, 0, 0, 0, 0];
  - time of day as a one-hot vector of length 288. 08:00 is index 96.

  The two are joined (295 numbers) and passed through an MLP.
- STE = where + when, added and spread to every (time, sensor) cell: `(B, 24, N, 64)`. The first 12 steps are `STE_P`, the last 12 `STE_Q`.
- `use_dow=False` (`--no_dow`) drops the day-of-week part. Use it for weekday-only training: otherwise the Saturday and Sunday rows of the first layer never receive any training.

### 8.2 `NonLinearAdaptiveGraph` (Eq. 5-6)
Graph WaveNet: `softmax(ReLU(E1 E2^T))`, a plain product of two embeddings. STIGNF first passes each embedding through its own weight matrix and a tanh:

```
left  = tanh(V1 @ A1)     (N x D)
right = tanh(V2 @ A2)     (N x D)
A_adp = softmax( ReLU(left @ right^T) )    rows sum to 1
```

The extra matrices A1 and A2 let the model bend the embedding space before comparing sensors. That is the "non-linear" part. The input is nothing: the graph depends only on learned numbers, so it is the same for every sample. It is a static, learned graph.

### 8.3 `TCNN` (Eq. 3)
Two time convolutions with different kernel sizes (3 and 2 by default):

```
pad the time axis by (3-1)+(2-1) = 3 steps (1 at the start, 2 at the end)
H_mid  = GeLU( conv_k3(padded H) )      length 12 + 3 - 2 = 13
H_TCNN = tanh( dropout( conv_k2(H_mid) ) )   length 13 - 1 = 12
```

So the output has the same length as the input. Later steps add `H_TCNN` to other tensors, so the lengths must match.

### 8.4 `AGCN` (Eq. 4, 7)

```
H = A_adp (graph mixing over sensors) applied to H_TCNN, then W (channel mixing)
H_AGCN = H * P + H_TCNN
```

`P` is a learnable tensor of shape (12, N, 64) that scales every time/sensor/channel cell. It starts at all ones and belongs to the STIGCN block, which shares it with DGCN.

### 8.5 `DynamicGraph` and `DGCN` (Eq. 8-11)
STIGNF builds a new graph for every sample from the data itself, in two ways, and then blends them:
- **A_dyn1** = `softmax(ReLU(H . mu / sqrt(64)))`. `mu` has shape (12, 64, N). For each sensor n, its whole (12 x 64) recent history is compared with a learned "profile" of every sensor m, which gives a score for the pair (n, m).
- **A_dyn2** = `softmax(ReLU(H_sum H_sum^T / sqrt(64)))`. First each sensor's features are summed over time; then every pair of sensors is compared directly. Similar sensors get large scores.
- **A_dyn** = `softmax(FC([A_dyn1, A_dyn2]))`. A tiny linear layer (2 numbers in, 1 out) blends the two scores for every pair, and softmax makes the rows sum to 1.

`DGCN` then does what AGCN does, with the sample's own graph: `(A_dyn H_TCNN W) * P + H_TCNN`. **This is a different dynamic graph from your SACAIR hypernetwork in `model.py`.** STIGNF's is attention-like, while yours is generated by a hypernetwork from DGCRN's idea.

### 8.6 `STIGCN` and STILS (Eq. 3-15)
Picture two experts. AGCN knows the stable road structure; DGCN knows what is happening right now. STILS lets each one adjust the other:

```
1. H_TCNN = TCNN(H)                                (Eq. 3)
2. H_AGCN = AGCN(H_TCNN)    H_DGCN = DGCN(H_TCNN)  (Eq. 4-11)
3. HA = H_AGCN * tanh(H_DGCN)                      (Eq. 12) "the dynamic expert modulates the adaptive one"
   HD = H_DGCN * tanh(H_AGCN)                      (and the other way round)
4. H_AGCN = H_AGCN + HA     H_DGCN = H_DGCN + HD   (Eq. 13)
5. H_AGCN = AGCN(TCNN_a(H_AGCN))                   (Eq. 14) second pass, with the same AGCN
   H_DGCN = DGCN(TCNN_d(H_DGCN))                   and DGCN layers, each with a fresh TCNN
6. out = GeLU( FC( [H_TCNN, H_AGCN, H_DGCN] ) )    (Eq. 15) 3 x 64 channels -> 64
```

Step 3 uses the values from before step 4 for both lines; the code computes `ha` and `hd` first for that reason.

### 8.7 `TransformAttention` (Eq. 16-17)
Question it answers: "to describe future step q, which past steps p matter?"
- **query** = GeLU(FC(STE_Q)): what each future step is (its day and time);
- **key** = GeLU(FC(STE_P)): what each past step was;
- **value** = GeLU(FC(encoder output)): what was observed then.

For each sensor separately, it computes `scores = query . key / sqrt(8)`, applies softmax over the 12 past steps to get weights, and takes the weighted sum of the values. This happens in 8 "heads" of 8 channels each, so each head can focus on different things. The heads are joined back to 64 channels, then FC and GeLU. (The paper's printed Eq. 16 swaps query and key; the code follows the paper's text and figure. See `code_changes.md`, choice 8.)

### 8.8 `STIGNF.forward(x, ycov)` in order
1. Split `x` into the speed (channel 0) and the calendar channels. Decode the time-of-day index (0 to 287) and the day of week (0 to 6) for the 12 past steps (from `x`) and the 12 future steps (from `ycov`).
2. `STE = STEmbedding(...)`, then split it into `STE_P` and `STE_Q`.
3. `adj = adaptive_graph()`: one N x N graph, shared by all blocks.
4. `H = input_fc(speed)`.
5. Encoder: `H = H + STIGCN(H + STE_P, adj)`.
6. `H = TransformAttention(H, STE_P, STE_Q)`.
7. Decoder: `H = H + STIGCN(H + STE_Q, adj)`.
8. `output_fc(H)`, shape `(B, 12, N, 1)`.

Only the calendar of the future steps is used, never their speeds. `test_stignf_codebase.py` checks this.

Size: 891,911 parameters on METR-LA and 1,269,511 on PEMS-BAY. The biggest pieces are `mu` (12 x 64 x N) and `P` (12 x N x 64) in each block, which grow with the number of sensors.

---

## Part 9. One training step, start to finish

```
train.py   for (x, y) in train_loader:                 numpy (64, 12, N, C)
train.py     trainx, trainy, ycov = to_model_inputs(x, y)   tensors, channels moved to axis 1
engine.py    trainer.train(trainx, trainy, ycov)
engine.py      model.train(); optimizer.zero_grad()
engine.py      output = trainer.predict(trainx, ycov)
model*.py        gwnet.forward(padded x)  OR  STIGNF.forward(x, ycov)   ->  (64, 12, N, 1)
engine.py      output -> (64, 1, N, 12); scaler.inverse_transform -> mph
util.py        loss = masked_mae(prediction, truth)
engine.py      loss.backward(); clip to 5; optimizer.step()     weights change a little
train.py     store the loss; after all batches -> validation -> checkpoint
```

---

## Part 10. Running the study

Assume METR-LA, the shift folders, and a GPU at `cuda:0`. For PEMS-BAY, change the data folder, use `adj_mx_bay.pkl`, and add `--num_nodes 325`.

```
# once
python generate_matched_shift_data.py --traffic_df_filename data/metr-la.h5 --output_dir data/METR-LA-SHIFT --dow
mkdir garage

# one variant (here A_nl), one condition (S), one seed
python train.py --device cuda:0 --data data/METR-LA-SHIFT/S --adjdata data/sensor_graph/adj_mx.pkl \
   --gcn_bool --addaptadj --aptonly --randomadj --adptype nonlinear \
   --seed 42 --save garage/metr_S_nl_s42 --lr_milestones 30 70 90 --patience 15

# test the same checkpoint on the weekday and the weekend subsets
python test.py --device cuda:0 --data data/METR-LA-SHIFT/S --adjdata data/sensor_graph/adj_mx.pkl \
   --gcn_bool --addaptadj --aptonly --randomadj --adptype nonlinear \
   --checkpoint garage/metr_S_nl_s42_exp1_best_<loss>.pth --test_file data/METR-LA-SHIFT/S/test_weekday.npz
(repeat with test_weekend.npz)
```

Repeat for each variant (Part 7.7 flags), each condition (`S` and `R`), each seed and each dataset. The shift penalty of a variant is its weekend MAE in S minus its weekend MAE in R.

---

## Part 11. Exercises to learn by doing

1. **Shapes.** In `model_stignf.py -> STIGNF.forward`, add `print(h.shape)` after each step and run `test_stignf_codebase.py`. Check that the shapes match Part 8.8, then remove the prints.
2. **See a graph.** After a short training run, call `model.adaptive_adj()` (Graph WaveNet) or `model.adaptive_graph()` (STIGNF) and draw it with `matplotlib.pyplot.imshow`. Compare it with the distance graph.
3. **Linear versus non-linear.** Write the two adaptive-graph formulas on paper for N = 3 sensors and D = 2. Compute one entry by hand.
4. **Receptive field.** Change `blocks` or `layers` in `gwnet` and predict the new time lengths (Part 7.2) before printing them.
5. **TCNN padding.** Try `--tcnn_kernels 5 3`. Work out the padding (5-1+3-1 = 6) and the lengths after each convolution.
6. **Masking.** Make a tiny tensor with some zeros and compare `masked_mae` with a plain mean absolute error.
7. **Data labels.** Open `split_summary.json` and find which dates the 6 METR-LA test weekend days are. Check them in a calendar.

---

## Part 12. Glossary

| Word | Meaning here |
| --- | --- |
| adjacency matrix | N x N table of how strongly sensors are connected |
| adaptive graph | an adjacency matrix learned from data, the same for every sample |
| dynamic graph | an adjacency matrix computed from each input window |
| support | one of the matrices a graph convolution uses (`supports` list) |
| transition matrix | adjacency with rows divided by their sums (rows sum to 1) |
| diffusion steps (K) | how many hops the graph convolution takes (2) |
| dilation | the gap between the time steps a convolution looks at |
| receptive field | how many input steps influence one output (13 in Graph WaveNet) |
| horizon | how far ahead a prediction is: horizon 3 = 15 min, 12 = 60 min |
| embedding | learned vector describing a sensor or a time |
| node2vec | method that turns a graph into node embeddings using random walks |
| one-hot | a vector of zeros with a single 1 marking a category |
| attention | weighted average where the weights come from comparing queries and keys |
| head | one of several parallel attention computations |
| hypernetwork | a small network that produces parameters (here, a graph) for another network |
| STE | spatial-temporal embedding (STIGNF) |
| STILS | spatial-temporal interactive learning strategy: the AGCN/DGCN cross-modulation |
| TA | transform attention |
| masked metric | an error measure that ignores missing (zero) readings |
| checkpoint | saved model weights (`.pth`) |
| condition S / R | weekday-only training / size-matched all-days training |

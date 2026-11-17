# GraphWavenet(STIGNF)

This folder starts from `GraphWavenet(DGCRN)` and adds two things:

1. **STIGNF's non-linear adaptive graph inside the Graph WaveNet backbone** (`--adptype nonlinear`), for the controlled graph-construction study.
2. **A from-scratch implementation of the full STIGNF model** (`--model stignf`). The STIGNF authors have not released code (Yin and Xia, IJCNN 2025).

The default settings reproduce `GraphWavenet(DGCRN)` exactly. Every change is listed in `code_changes.md`. `learning_notes.md` explains how all the files work together.

## 1. Data

Put the raw files here (the `data` folder is git-ignored):

```
data/metr-la.h5   data/pems-bay.h5
data/sensor_graph/adj_mx.pkl   data/sensor_graph/adj_mx_bay.pkl
```

The `.h5` files come from the DCRNN download links in the Graph WaveNet README. The adjacency pickles are in the DCRNN repository under `data/sensor_graph/`.

**Standard split** (as before). Add `--dow` if you will train STIGNF. Graph WaveNet ignores the extra channel.

```
python generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la.h5 --dow
```

`generate_training_data.py` holds every window in memory as float64. With `--dow`, the final arrays alone take about 4 GB for METR-LA and 10 GB for PEMS-BAY, and building them needs more. On a small machine (Colab, for example), use `generate_matched_shift_data.py ... --write_standard` instead. It writes the same split as float32 to `<output_dir>/standard/`.

**Matched weekday/weekend shift split** for the IJCNN protocol. It writes `S/` (weekday-only training) and `R/` (size-matched all-days training). Each folder gets its own copy of the test files: `test.npz`, `test_weekday.npz` and `test_weekend.npz`. It also writes `split_summary.json` with all the counts.

```
python generate_matched_shift_data.py --traffic_df_filename data/metr-la.h5 --output_dir data/METR-LA-SHIFT --dow
python generate_matched_shift_data.py --traffic_df_filename data/pems-bay.h5 --output_dir data/PEMS-BAY-SHIFT --dow
```

`--holidays 2017-01-02,2017-01-16,2017-02-20,2017-05-29` counts those US holidays as weekend days. With `--holiday_mode drop`, windows that touch them are removed instead.

**Spatial embedding for STIGNF**. This step needs `pip install gensim`. At the default 1000 epochs it takes roughly 1 hour (METR-LA) to 1.5 hours (PEMS-BAY) on 2 CPU cores. More `--workers` make it faster.

```
python generate_se.py --adjdata data/sensor_graph/adj_mx.pkl --output data/sensor_graph/SE_METR-LA.txt
python generate_se.py --adjdata data/sensor_graph/adj_mx_bay.pkl --output data/sensor_graph/SE_PEMS-BAY.txt
```

Ready-made alternative: `METRLA/SE_metrla.txt` and `PEMSBAY/SE_pemsbay.txt` in the DL-Traff-Graph repository (github.com/deepkashiwa20/DL-Traff-Graph). They were made with GMAN's script and the same settings. Their sensor order matches `adj_mx.pkl` and `adj_mx_bay.pkl` (checked).

## 2. The graph variants on the Graph WaveNet backbone

| Variant | Flags |
| --- | --- |
| A_I, no spatial information | `--gcn_bool --adjtype identity` |
| A_dist, distance graph | `--gcn_bool --adjtype doubletransition` |
| A_lin, Graph WaveNet adaptive | `--gcn_bool --addaptadj --aptonly --randomadj` |
| A_nl, STIGNF non-linear adaptive | `--gcn_bool --addaptadj --aptonly --randomadj --adptype nonlinear` |
| A_dyn, input-conditioned hypernetwork (SACAIR version) | `--adjtype doubletransition --dynamicadj` (no `--gcn_bool`) |

Example (METR-LA, weekday-only condition, IJCNN training recipe):

```
python train.py --device cuda:0 --data data/METR-LA-SHIFT/S --adjdata data/sensor_graph/adj_mx.pkl \
  --gcn_bool --addaptadj --aptonly --randomadj --adptype nonlinear \
  --seed 42 --save garage/metr_S_nl_s42 --lr_milestones 30 70 90 --patience 15
python test.py --device cuda:0 --data data/METR-LA-SHIFT/S --adjdata data/sensor_graph/adj_mx.pkl \
  --gcn_bool --addaptadj --aptonly --randomadj --adptype nonlinear \
  --checkpoint garage/metr_S_nl_s42_exp1_best_<loss>.pth --test_file data/METR-LA-SHIFT/S/test_weekend.npz
```

For PEMS-BAY add `--num_nodes 325` and use `adj_mx_bay.pkl`. Create the `garage/` folder before training.

## 3. The full STIGNF model

STIGNF paper settings: batch 16, AdamW, learning rate 0.001, 150 epochs with early stopping, D = 64, 8 heads of size 8.

```
python train.py --device cuda:0 --model stignf --data data/METR-LA --adjdata data/sensor_graph/adj_mx.pkl \
  --se_path data/sensor_graph/SE_METR-LA.txt --batch_size 16 --optimizer adamw --epochs 150 --patience 15
```

If training uses weekdays only, add `--no_dow`. Without it, the weekend day-of-week inputs are never trained.

## 4. New command-line options (train.py and test.py)

`--model {gwnet,stignf}`, `--adptype {linear,nonlinear}`, `--adp_dim`, `--se_path`, `--d_model`, `--num_heads`, `--enc_layers`, `--dec_layers`, `--tcnn_kernels K1 K2`, `--steps_per_day`, `--no_dow`, `--optimizer {adam,adamw}` (train only), `--lr_milestones`, `--lr_gamma`, `--patience` (train only), `--test_file` (test only), `--dynamicadj` (test only, now matches train).

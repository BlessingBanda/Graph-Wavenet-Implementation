# GraphWavenet_IJCNN

Everything for the IJCNN experiments in one folder: the six graph variants on the
Graph WaveNet backbone (`id`, `dist`, `lin`, `nl`, `dyn`, `dynnp`) and the full STIGNF
reference model (`stignf`, `stignfdow`), all trained by one `train.py` on one data
pipeline with one evaluation.

The `GraphWavenet`, `GraphWavenet(DGCRN)` and `GraphWavenet(STIGNF)` folders are left as
they were. For `id`, `dist` and `lin` this folder's code gives bit-identical results to
`GraphWavenet` (see `CHANGES.md`, Verification).

## Setup (once)
```
ln -s ~/research_project/data data
python prepare_regimes.py --h5 data/metr-la.h5  --name METR-LA  --out_root data
python prepare_regimes.py --h5 data/pems-bay.h5 --name PEMS-BAY --out_root data
python prepare_regimes.py --h5 data/metr-la.h5  --name METR-LA  --out_root data --dow
python prepare_regimes.py --h5 data/pems-bay.h5 --name PEMS-BAY --out_root data --dow
pip install gensim
python generate_se.py --adjdata data/sensor_graph/adj_mx.pkl     --output data/sensor_graph/SE_METR-LA.txt
python generate_se.py --adjdata data/sensor_graph/adj_mx_bay.pkl --output data/sensor_graph/SE_PEMS-BAY.txt
```
(The first two `prepare_regimes.py` lines are only needed on a machine that does not
have the `-ref` / `-shift` folders yet.)

## Run
```
bash run_experiments.sh                          # all variants; finished runs are skipped
VARIANTS="nl dyn dynnp" bash run_experiments.sh  # backbone variants only
```
Variants, recipes and parameter counts: `CHANGES.md`.

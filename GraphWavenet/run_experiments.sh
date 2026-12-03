#!/usr/bin/env bash
# run_experiments.sh - runs the Graph WaveNet graph-construction experiments one after another.
#
# Run from anywhere, ideally inside tmux:
#     ./run_experiments.sh
# Smoke test (one short run) by overriding settings in front of the command:
#     EPOCHS=1 SEEDS=42 DATASETS=metr REGIMES=ref VARIANTS=lin ./run_experiments.sh
#
# Naming: {dataset}_{variant}_{regime}_s{seed}, e.g. metr_lin_shift_s42
# Results: $EXP/<variant>/garage/<run>/   best.pth, metrics.csv, history.csv, window_mae_*.npy, DONE
#          $EXP/<variant>/logs/<run>_<timestamp>.log
#          $EXP/<variant>/timing/<run>.csv
#          $EXP/progress.log   (one line per start / OK / FAILED)

set -u

# ---------------- settings (override with NAME=value ./run_experiments.sh) ----------------
ROOT=${ROOT:-$HOME/research_project}
CODE=${CODE:-$ROOT/Graph-Wavenet-Implementation/GraphWavenet}
DATA=${DATA:-$ROOT/data}
EXP=${EXP:-$ROOT/experiments}
VENV=${VENV:-$ROOT/.venv}
DEVICE=${DEVICE:-cuda:0}
EPOCHS=${EPOCHS:-100}
SEEDS=${SEEDS:-"42 123 456 789 1011"}
DATASETS=${DATASETS:-"metr bay"}
REGIMES=${REGIMES:-"ref shift"}
VARIANTS=${VARIANTS:-"id dist lin"}        # nl / dyn / stignf live in the other folders
# ------------------------------------------------------------------------------------------

source "$VENV/bin/activate"
cd "$CODE" || { echo "Code folder not found: $CODE"; exit 1; }

variant_flags() {
  case "$1" in
    id)   echo "--gcn_bool --adjtype doubleidentity" ;;
    dist) echo "--gcn_bool --adjtype doubletransition" ;;
    lin)  echo "--gcn_bool --addaptadj --aptonly --randomadj --dual_adaptive" ;;
    *)    echo "UNKNOWN" ;;
  esac
}

dataset_flags() {   # dataset regime
  case "$1" in
    metr) echo "--data $DATA/METR-LA-$2 --adjdata $DATA/sensor_graph/adj_mx.pkl --num_nodes 207" ;;
    bay)  echo "--data $DATA/PEMS-BAY-$2 --adjdata $DATA/sensor_graph/adj_mx_bay.pkl --num_nodes 325" ;;
    *)    echo "UNKNOWN" ;;
  esac
}

# ---- checks before starting, so a whole night is never wasted ----
for v in $VARIANTS; do
  [ "$(variant_flags "$v")" = "UNKNOWN" ] && { echo "ERROR: unknown variant '$v' (this folder runs: id dist lin)"; exit 1; }
done
for d in $DATASETS; do for r in $REGIMES; do
  dir=$( [ "$d" = metr ] && echo "$DATA/METR-LA-$r" || echo "$DATA/PEMS-BAY-$r" )
  [ "$(dataset_flags "$d" "$r")" = "UNKNOWN" ] && { echo "ERROR: unknown dataset '$d'"; exit 1; }
  [ -f "$dir/train.npz" ] || { echo "ERROR: $dir/train.npz missing - run prepare_regimes.py first"; exit 1; }
done; done
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() or '$DEVICE'=='cpu' else 1)" \
  || { echo "ERROR: GPU not available to PyTorch"; exit 1; }

mkdir -p "$EXP"
PROGRESS="$EXP/progress.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$PROGRESS"; }

# Seed is the outer loop: each finished seed is a complete comparison of all variants.
for s in $SEEDS; do
  for d in $DATASETS; do
    for r in $REGIMES; do
      for v in $VARIANTS; do
        RUN="${d}_${v}_${r}_s${s}"
        RUN_DIR="$EXP/$v/garage/$RUN"
        if [ -f "$RUN_DIR/DONE" ]; then
          log "SKIP   $RUN (already done)"; continue
        fi
        mkdir -p "$RUN_DIR" "$EXP/$v/logs" "$EXP/$v/timing"
        rm -f "$EXP/$v/timing/$RUN.csv"            # a rerun replaces an unfinished timing row
        LOG="$EXP/$v/logs/${RUN}_$(date +%Y%m%d_%H%M).log"
        log "START  $RUN"

        python -u train.py --device "$DEVICE" --seed "$s" --epochs "$EPOCHS" \
          $(dataset_flags "$d" "$r") $(variant_flags "$v") \
          --run_name "$RUN" --run_dir "$RUN_DIR" --timing_csv "$EXP/$v/timing/$RUN.csv" \
          > "$LOG" 2>&1

        if [ $? -eq 0 ]; then
          touch "$RUN_DIR/DONE"
          log "OK     $RUN  $(grep -m1 '^\[test\] average' "$LOG" | sed 's/.*: //')"
        else
          log "FAILED $RUN (see $LOG)"
        fi
      done
    done
  done
done
log "ALL DONE"

#!/usr/bin/env bash
# run_experiments.sh - runs the graph-construction experiments one after another.
#
# Run from anywhere, ideally inside tmux:
#     ./run_experiments.sh                      (every variant; finished runs are skipped)
#     VARIANTS="nl dyn dynnp" ./run_experiments.sh
# Smoke test (one short run):
#     EPOCHS=1 SEEDS=42 DATASETS=metr REGIMES=ref VARIANTS=nl ./run_experiments.sh
#
# Naming: {dataset}_{variant}_{regime}_s{seed}, e.g. metr_nl_shift_s42
# Results: $EXP/<variant>/garage/<run>/   best.pth, metrics.csv, history.csv, window_mae_*.npy, DONE
#          $EXP/<variant>/logs/<run>_<timestamp>.log
#          $EXP/<variant>/timing/<run>.csv
#          $EXP/progress.log   (one line per start / OK / FAILED)
#
# Variants
#   id         identity control I_N (both transitions)                 Graph WaveNet recipe
#   dist       predefined distance graph A_dist                        Graph WaveNet recipe
#   lin        linear adaptive graph A_lin (dual)                      Graph WaveNet recipe
#   nl         non-linear adaptive graph A_nl (dual, STIGNF formula)   Graph WaveNet recipe
#   dyn        input-conditioned graph A_dyn, hypernetwork prior A_dist
#   dynnp      input-conditioned graph A_dyn, hypernetwork prior I_N (no physical prior)
#   stignf     full STIGNF, own recipe, no day-of-week (R and S)
#   stignfdow  full STIGNF, own recipe, with day-of-week (R only)

set -u

# ---------------- settings (override with NAME=value ./run_experiments.sh) ----------------
ROOT=${ROOT:-$HOME/research_project}
CODE=${CODE:-$ROOT/Graph-Wavenet-Implementation/GraphWavenet_IJCNN}
DATA=${DATA:-$ROOT/data}
EXP=${EXP:-$ROOT/experiments}
VENV=${VENV:-$ROOT/.venv}
DEVICE=${DEVICE:-cuda:0}
EPOCHS=${EPOCHS:-100}                # Graph WaveNet variants (paper Section III-C1)
STIGNF_EPOCHS=${STIGNF_EPOCHS:-150}  # STIGNF paper's recipe
SEEDS=${SEEDS:-"42 123 456 789 1011"}
DATASETS=${DATASETS:-"metr bay"}
REGIMES=${REGIMES:-"ref shift"}
VARIANTS=${VARIANTS:-"id dist lin nl dyn dynnp stignf stignfdow"}
# ------------------------------------------------------------------------------------------

source "$VENV/bin/activate"
cd "$CODE" || { echo "Code folder not found: $CODE"; exit 1; }

variant_flags() {
  case "$1" in
    id)        echo "--gcn_bool --adjtype doubleidentity" ;;
    dist)      echo "--gcn_bool --adjtype doubletransition" ;;
    lin)       echo "--gcn_bool --addaptadj --aptonly --randomadj --dual_adaptive" ;;
    nl)        echo "--gcn_bool --addaptadj --aptonly --randomadj --dual_adaptive --adptype nonlinear" ;;
    dyn)       echo "--gcn_bool --dynamicadj --adjtype doubletransition" ;;
    dynnp)     echo "--gcn_bool --dynamicadj --adjtype doubleidentity" ;;
    stignf)    echo "--model stignf --batch_size 16 --optimizer adamw --milestones none --no_dow" ;;
    stignfdow) echo "--model stignf --batch_size 16 --optimizer adamw --milestones none" ;;
    *)         echo "UNKNOWN" ;;
  esac
}

is_stignf() { [ "$1" = stignf ] || [ "$1" = stignfdow ]; }

data_dir() {   # dataset regime variant
  local name; name=$( [ "$1" = metr ] && echo METR-LA || echo PEMS-BAY )
  local suffix=""; [ "$3" = stignfdow ] && suffix="-dow"
  echo "$DATA/$name-$2$suffix"
}

dataset_flags() {   # dataset regime variant
  local dir; dir=$(data_dir "$1" "$2" "$3")
  local se=""
  case "$1" in
    metr) is_stignf "$3" && se="--se_path $DATA/sensor_graph/SE_METR-LA.txt"
          echo "--data $dir --adjdata $DATA/sensor_graph/adj_mx.pkl --num_nodes 207 $se" ;;
    bay)  is_stignf "$3" && se="--se_path $DATA/sensor_graph/SE_PEMS-BAY.txt"
          echo "--data $dir --adjdata $DATA/sensor_graph/adj_mx_bay.pkl --num_nodes 325 $se" ;;
    *)    echo "UNKNOWN" ;;
  esac
}

skip_combo() {   # stignfdow is a Reference-only accuracy check
  [ "$3" = stignfdow ] && [ "$2" = shift ]
}

# ---- checks before starting, so a whole night is never wasted ----
for v in $VARIANTS; do
  [ "$(variant_flags "$v")" = "UNKNOWN" ] && { echo "ERROR: unknown variant '$v'"; exit 1; }
done
for d in $DATASETS; do
  [ "$d" = metr ] || [ "$d" = bay ] || { echo "ERROR: unknown dataset '$d'"; exit 1; }
  for r in $REGIMES; do for v in $VARIANTS; do
    skip_combo "$d" "$r" "$v" && continue
    dir=$(data_dir "$d" "$r" "$v")
    [ -f "$dir/train.npz" ] || { echo "ERROR: $dir/train.npz missing - run prepare_regimes.py first"; exit 1; }
    if is_stignf "$v"; then
      se=$( [ "$d" = metr ] && echo "$DATA/sensor_graph/SE_METR-LA.txt" || echo "$DATA/sensor_graph/SE_PEMS-BAY.txt" )
      [ -f "$se" ] || { echo "ERROR: $se missing - run generate_se.py first"; exit 1; }
    fi
  done; done
done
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
        skip_combo "$d" "$r" "$v" && continue
        RUN="${d}_${v}_${r}_s${s}"
        RUN_DIR="$EXP/$v/garage/$RUN"
        if [ -f "$RUN_DIR/DONE" ]; then
          log "SKIP   $RUN (already done)"; continue
        fi
        mkdir -p "$RUN_DIR" "$EXP/$v/logs" "$EXP/$v/timing"
        rm -f "$EXP/$v/timing/$RUN.csv"            # a rerun replaces an unfinished timing row
        LOG="$EXP/$v/logs/${RUN}_$(date +%Y%m%d_%H%M).log"
        EP=$EPOCHS; is_stignf "$v" && EP=$STIGNF_EPOCHS
        log "START  $RUN"

        python -u train.py --device "$DEVICE" --seed "$s" --epochs "$EP" \
          $(dataset_flags "$d" "$r" "$v") $(variant_flags "$v") \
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

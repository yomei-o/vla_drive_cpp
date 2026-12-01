#!/bin/sh
# 学習の全工程（ビルドマシン用。w64devkit の sh で実行）:
#   BC 用データ → 学習 → DAgger を ITERS 回 → 評価
# 使い方: sh pipeline.sh [ITERS] [PROCS]
set -e
ITERS=${1:-3}
P=${2:-20}
PY=${PY:-python}
g++ -O2 -march=native -std=c++17 -Icpp tools/vla_tool.cpp -o build/vla_tool.exe
./build/vla_tool.exe texts model/texts.tsv
mkdir -p data out
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -f model/p0.bin ]; then
  log "BC data"
  i=0; while [ $i -lt $P ]; do ./build/vla_tool.exe gen data/d0_$i 20 $((100 + i)) > out/gen0_$i.log & i=$((i + 1)); done; wait
  cat out/gen0_*.log | awk '{s += $2} END {print "samples", s}'
  log "BC train"
  "$PY" python/train.py model/p0.bin model/texts.tsv data/d0_* --epochs 15 --bs 512 --lr 2e-3 > out/train0.log 2>&1
  tail -2 out/train0.log
fi
k=1
while [ $k -le $ITERS ]; do
  if [ ! -f model/p$k.bin ]; then
    prev=model/p$((k - 1)).bin
    log "DAgger $k: data with $prev"
    i=0; while [ $i -lt $P ]; do ./build/vla_tool.exe gen data/d${k}_$i 12 $((1000 * k + i)) $prev 0.8 > out/gen${k}_$i.log & i=$((i + 1)); done; wait
    cat out/gen${k}_*.log | awk '{s += $2; c += $6} END {print "samples", s, "crash/offroad episodes", c}'
    log "DAgger $k: train"
    "$PY" python/train.py model/p$k.bin model/texts.tsv data/d*_* --epochs 6 --bs 512 --lr 1e-3 --init $prev > out/train$k.log 2>&1
    tail -2 out/train$k.log
  fi
  k=$((k + 1))
done
last=model/p$ITERS.bin
log "eval $last"
./build/vla_tool.exe eval $last 20 train > out/eval_train.txt 2> out/eval_train.err &
./build/vla_tool.exe eval $last 20 test > out/eval_test.txt 2> out/eval_test.err &
./build/vla_tool.exe eval expert 20 test > out/eval_expert.txt 2> out/eval_expert.err &
wait
echo "== train phrases"; cat out/eval_train.txt
echo "== test phrases (never seen in training)"; cat out/eval_test.txt
echo "== expert"; cat out/eval_expert.txt
log "done"

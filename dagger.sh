#!/bin/sh
# DAgger: 今の方策に運転させ、その時お手本ならどうしたかを正解として集めて学習し直す。
# 使い方: sh dagger.sh 開始反復 終了反復   （model/p{k-1}.bin から model/p{k}.bin を作る）
set -e
for k in $(seq $1 $2); do
  prev=model/p$((k-1)).bin
  for i in 0 1 2 3; do ./build/vla_tool.exe gen data/d${k}_$i 50 $((1000*k+i)) $prev 0.8 & done; wait
  python python/train.py model/p$k.bin model/texts.tsv data/d*_? --epochs 6 --init $prev --lr 1e-3 > out/train$k.log 2>&1
  tail -1 out/train$k.log | cat; grep epoch out/train$k.log | tail -1
  ./build/vla_tool.exe eval model/p$k.bin 20 train
done

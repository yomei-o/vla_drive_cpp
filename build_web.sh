#!/bin/sh
# ブラウザ版をビルドして docs/ に置く（GitHub Pages は docs/ を公開する）。
# 使い方: sh build_web.sh [policy.bin]   既定は model/policy.bin
set -e
POLICY=${1:-model/policy.bin}
POLICY_SIG=${2:-model/policy_siglip.bin}
EMSDK=${EMSDK:-C:/prog/emsdk/emsdk}
export EM_CONFIG=$EMSDK/.emscripten
EMXX="$EMSDK/upstream/emscripten/em++.bat"
[ -f "$EMXX" ] || EMXX="$EMSDK/upstream/emscripten/em++"
mkdir -p docs
"$EMXX" -O3 -msimd128 -std=c++17 -Icpp -Icpp/siglip web/main.cpp -o docs/vla_drive.js \
  -sMODULARIZE=1 -sEXPORT_NAME=createVD -sALLOW_MEMORY_GROWTH=1 -sENVIRONMENT=web \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_vd_init,_vd_set_text,_vd_set_mode,_vd_set_view,_vd_set_keys,_vd_set_npc,_vd_sig_load,_vd_sig_needed,_vd_sig_add_chunk,_vd_sig_set_text,_vd_set_textmode,_vd_set_ped,_vd_new_track,_vd_reset,_vd_step,_vd_fb,_vd_cam,_vd_info \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAP32,lengthBytesUTF8,stringToUTF8,FS \
  -sFORCE_FILESYSTEM=1 -sMAXIMUM_MEMORY=4GB -fexceptions   --embed-file "$POLICY@/policy.bin" --embed-file "$POLICY_SIG@/policy_siglip.bin"
# SigLIP 2 の言葉側（vla_arm_cpp と同じ分け方）は docs/siglip/ に置いたまま、使うときに JS が取ってくる
cp model/html5_entities.txt docs/siglip/html5_entities.txt
cp web/index.html docs/index.html
touch docs/.nojekyll
ls -la docs

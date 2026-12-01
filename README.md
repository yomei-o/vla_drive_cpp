# vla_drive_cpp — 言葉で指示する自動運転（C++ VLA ＋ WebAssembly）

**デモ: https://yomei-o.github.io/vla_drive_cpp/**

2 車線の周回コースを走る 3D の車を、C++ で書いた小さな VLA（Vision-Language-Action）モデルが運転します。
入力は **車載カメラの画像 80×40** と **指示文（日本語・英語）** だけで、出力は **舵角と目標速度** です。
全体を Emscripten で 1 つの Wasm（重みも埋め込み、約 2.3 MB）にして GitHub Pages で配信しています。

- 指示の例: 「左車線を走って」「右車線を走って」「ゆっくり走って」「前の車を追い越して」「止まって」「hurry up」…
- 左側通行です。左が走行車線、右が追い越し車線。「急いで」系では前の遅い車を右から抜いて左へ戻ります。
- 運転手は「VLA」「お手本（ルールベース）」「手動（矢印キー / WASD）」を切り替えられます。

## WebGL は使っていません

3D 描画は自作のソフトウェア・ラスタライザ（`cpp/render.hpp`）です。三角形を透視投影し、z バッファと距離フォグで塗り、
RGBA のバッファを JS が 2D canvas に `putImageData` で貼るだけなので、**WebGL が使えない PC でも動きます**。
はじめは raylib を候補にしましたが、raylib の Web 版は WebGL が必須なので採用しませんでした。
空と芝生は行ごとに地面との交点を一次式で出して塗るので、640×360 でも軽く動きます。

## VLA の中身（`cpp/policy.hpp`、約 52 万パラメータ）

```
画像 3×40×80 ─ conv5x5/2(24) ─ conv3x3/2(32) ─ conv3x3/2(48) ─ conv3x3(64) ─ fc 128 ─┐
                                                                                      ├ FiLM: h·(1+γ)+β ─ [h, 速度] ─ fc 64 ─ (舵角, 目標速度)
指示文 ─ 文字 1〜3-gram をハッシュ(2048) ─ 埋め込み 32 の平均 ─ fc 64 ──── γ, β ────┘
                                                              └─ 意図の分類（画面の「解釈」バー）
```

- 言葉の部分は文字 n-gram のハッシュなので、辞書もトークナイザのファイルも要りません。日本語と英語を同じ仕組みで扱います。
- 学習は PyTorch（`python/train.py`）、推論は依存なしの C++ です。C++ と PyTorch の出力差は最大 6e-6 で一致を確認しています。

## 学習のしかた

1. **お手本**（`cpp/world.hpp` の `Expert`）: 他車の正確な位置とコース形状を知っているルールベースの運転手。
   pure pursuit で車線の中心を追い、前の車とは車間をとり、「追い越し」では右車線が空いていれば車線変更します。
2. **模倣学習（BC）**: お手本の操作にノイズを混ぜて走らせ、カメラ画像と「お手本ならこうした」をデータにします。
   指示文は 10 秒前後でランダムに切り替わるので、走行中に指示が変わる場面も学びます。
3. **DAgger**: 学習した VLA 自身に運転させ、そのとき見た画像にお手本の正解をつけて追加学習します
   （自分の失敗から立ち直る場面を覚えさせる）。
4. 言い回しは学習用（train）と、学習で一度も見せない評価用（test）に分けています（`cpp/lang.hpp`）。

コースは乱数で作り、seed 0〜3999 を学習、4000 以上を評価とデモに使っています（デモのコースは学習で見ていません）。

## 結果

（評価中。いま公開しているのは模倣学習（BC）だけの途中版のモデルです。DAgger 後に差し替えます。）

## ビルド

```sh
# ネイティブのツール（データ生成・評価・確認）
g++ -O2 -std=c++17 -Icpp tools/vla_tool.cpp -o build/vla_tool.exe
./build/vla_tool.exe texts model/texts.tsv
./build/vla_tool.exe gen data/d0_0 60 100                # BC 用データ
python python/train.py model/p0.bin model/texts.tsv data/d0_*
sh dagger.sh 1 3                                         # DAgger を 3 回
./build/vla_tool.exe eval model/p3.bin 20 test           # 閉ループ評価

# ブラウザ版（Emscripten）→ docs/
sh build_web.sh model/policy.bin
```

ファイル:

| | |
|---|---|
| `cpp/world.hpp` | コース生成、車の運動（自転車モデル）、他車、お手本の運転手 |
| `cpp/render.hpp` | ソフトウェア 3D ラスタライザと景色、車載カメラ |
| `cpp/lang.hpp` | 指示文の一覧と文字 n-gram ハッシュ |
| `cpp/policy.hpp` | VLA の推論 |
| `web/main.cpp`, `web/index.html` | ブラウザ版 |
| `tools/vla_tool.cpp` | データ生成・評価・推論の一致確認・連番画像 |
| `python/train.py` | 学習と重みの書き出し |

// sigtext.hpp — SigLIP 2 ViT-B/32-256 の言葉側で指示文を 768 次元（正規化済み）にする。
// 重みは vla_arm_cpp のブラウザ用の分け方そのまま:
//   tw0.bin + tw1.bin : 埋め込み表以外の重み（int8）
//   emb/eNNN.bin      : 埋め込み表を 1024 行ずつ（行ごとに scale(float32) + 768 個の int8）。文に出たトークンの塊だけ読む
//   tok.json          : Gemma のトークナイザ
// 実装（cpp/siglip/）は vla_arm_cpp / oshare_cpp のものをそのまま使っている。
#pragma once
#include "siglip/siglip_text.hpp"
#include <cstdio>
#include <functional>
#include <map>
#include <set>

namespace vd {

constexpr int SIG_D = 768;

struct SigText {
  clipvit::Weights tw;
  clipvit::SigTokenizer tk;
  std::map<int, std::string> chunks;  // 読み込んだ埋め込み表の塊
  bool ready = false;

  void load(const std::string& twBytes, const std::string& tokJson, const std::string& entities) {
    tw.load((const uint8_t*)twBytes.data(), twBytes.size());
    tk.load(tokJson, entities);
    ready = true;
  }
  std::vector<int> ids(const std::string& text) const { return tk.encode(text); }
  // この文に要る塊の番号
  std::vector<int> neededChunks(const std::string& text) const {
    std::set<int> s;
    for (int id : ids(text)) s.insert(id / 1024);
    std::vector<int> v;
    for (int c : s) if (!chunks.count(c)) v.push_back(c);
    return v;
  }
  void addChunk(int c, std::string bytes) { chunks[c] = std::move(bytes); }
  // 768 次元（L2 正規化）。要る塊がそろっていなければ空を返す
  std::vector<float> encode(const std::string& text) const {
    auto id = ids(text);
    std::vector<float> rows(id.size() * SIG_D);
    for (size_t i = 0; i < id.size(); i++) {
      auto it = chunks.find(id[i] / 1024);
      if (it == chunks.end()) return {};
      size_t o = (size_t)(id[i] % 1024) * (4 + SIG_D);
      float sc; std::memcpy(&sc, &it->second[o], 4);
      for (int d = 0; d < SIG_D; d++) rows[i * SIG_D + d] = (int8_t)it->second[o + 4 + d] * sc;
    }
    auto f = clipvit::encode_siglip_text_rows(tw, rows);
    double n = 0;
    for (float v : f) n += (double)v * v;
    n = std::sqrt(n);
    for (auto& v : f) v = (float)(v / n);
    return f;
  }
};

}  // namespace vd

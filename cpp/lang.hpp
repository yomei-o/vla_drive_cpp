// lang.hpp — 指示文と、その文字 n-gram のハッシュ化（日本語でも英語でも同じ仕組み）。
// train の言い回しだけで学習し、test の言い回しは評価で「初めて聞く言い方」として使う。
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "world.hpp"

namespace vd {

constexpr int VOCAB = 2048;
constexpr int MAX_TOK = 96;

// split: 0 = 学習用, 1 = 評価用（学習用と言葉が近い言い換え）, 2 = 難しい評価用（学習用とほとんど文字を共有しない言い換え）
struct Phrase { const char* text; int intent; int test; };

inline const std::vector<Phrase>& phrases() {
  static const std::vector<Phrase> P = {
      // 左車線キープ
      {"左車線を走って", KEEP_LEFT, 0}, {"左側の車線を維持して", KEEP_LEFT, 0},
      {"左のレーンをキープ", KEEP_LEFT, 0}, {"普通に走って", KEEP_LEFT, 0},
      {"左車線をそのまま走行", KEEP_LEFT, 0}, {"走行車線を走ってください", KEEP_LEFT, 0},
      {"keep the left lane", KEEP_LEFT, 0}, {"drive in the left lane", KEEP_LEFT, 0},
      {"stay left", KEEP_LEFT, 0}, {"just drive normally", KEEP_LEFT, 0},
      {"左の車線にいて", KEEP_LEFT, 1}, {"hold the left lane please", KEEP_LEFT, 1},
      // 右車線キープ
      {"右車線を走って", KEEP_RIGHT, 0}, {"右側の車線を維持して", KEEP_RIGHT, 0},
      {"右のレーンをキープ", KEEP_RIGHT, 0}, {"右車線に移って", KEEP_RIGHT, 0},
      {"追い越し車線を走って", KEEP_RIGHT, 0},
      {"keep the right lane", KEEP_RIGHT, 0}, {"drive in the right lane", KEEP_RIGHT, 0},
      {"stay right", KEEP_RIGHT, 0}, {"move to the right lane", KEEP_RIGHT, 0},
      {"右の車線にいて", KEEP_RIGHT, 1}, {"hold the right lane please", KEEP_RIGHT, 1},
      // ゆっくり
      {"ゆっくり走って", SLOW, 0}, {"安全運転で", SLOW, 0}, {"スピードを落として", SLOW, 0},
      {"のんびり行こう", SLOW, 0}, {"徐行して", SLOW, 0},
      {"drive slowly", SLOW, 0}, {"slow down", SLOW, 0}, {"take it easy", SLOW, 0},
      {"ゆっくりめでお願い", SLOW, 1}, {"go slow please", SLOW, 1},
      // 追い越し・急ぐ
      {"急いで", OVERTAKE, 0}, {"前の車を追い越して", OVERTAKE, 0}, {"飛ばして", OVERTAKE, 0},
      {"追い越しながら速く走って", OVERTAKE, 0}, {"遅い車は抜いて", OVERTAKE, 0},
      {"hurry up", OVERTAKE, 0}, {"overtake the cars ahead", OVERTAKE, 0},
      {"go fast and pass slower cars", OVERTAKE, 0},
      {"急いでるので抜いていって", OVERTAKE, 1}, {"pass them, we're in a hurry", OVERTAKE, 1},
      // 停止
      {"止まって", STOP, 0}, {"停車して", STOP, 0}, {"ストップ", STOP, 0}, {"ここで止めて", STOP, 0},
      {"stop", STOP, 0}, {"stop the car", STOP, 0}, {"stop here", STOP, 0},
      {"車を止めてください", STOP, 1}, {"please stop now", STOP, 1},
      // ---- 難しい評価用（split 2）。どの手がかりで当てるかを見るため、学習用とはなるべく違う言葉で
      {"いつも通りに運転して", KEEP_LEFT, 2}, {"cruise along as usual", KEEP_LEFT, 2},
      {"追い越し車線に入って", KEEP_RIGHT, 2}, {"use the passing lane", KEEP_RIGHT, 2},
      {"減速して", SLOW, 2}, {"安全第一でお願いします", SLOW, 2}, {"reduce your speed", SLOW, 2},
      {"スピードを上げて", OVERTAKE, 2}, {"追い抜いて", OVERTAKE, 2}, {"speed up and get past them", OVERTAKE, 2},
      {"ブレーキをかけて停まって", STOP, 2}, {"その場で待機", STOP, 2}, {"halt", STOP, 2}, {"bring the car to a halt", STOP, 2},
  };
  return P;
}

// 学習用の言い回しに付ける、意図とは関係のない飾りの言葉（どの意図にも同じように付ける）。
// 「ください」が特定の意図と結びつく、といった偶然の手がかりを消すため。1 文に付けるのは 1 つだけ。
inline bool isAscii(const char* s) { for (; *s; s++) if ((unsigned char)*s >= 0x80) return false; return true; }
inline std::vector<std::string> affixed(const char* base) {
  static const char* jaPre[] = {"すみません、", "じゃあ", "えっと、", "それでは"};
  static const char* jaSuf[] = {"ください", "お願い", "ね", "よ", "お願いします"};
  static const char* enPre[] = {"please ", "ok ", "hey ", "can you "};
  static const char* enSuf[] = {" please", " now", " ok", " thanks"};
  std::vector<std::string> v;
  bool en = isAscii(base);
  for (const char* p : en ? enPre : jaPre) v.push_back(std::string(p) + base);
  if (en) for (const char* s : enSuf) v.push_back(std::string(base) + s);
  else for (const char* s : jaSuf) v.push_back(std::string(base) + s);
  return v;
}

// UTF-8 をコードポイント列に。ASCII は小文字に、句読点と全角/半角スペースは区切りとして空白 1 つに。
inline std::vector<uint32_t> normalize(const std::string& s) {
  std::vector<uint32_t> cp;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = s[i];
    uint32_t u; int n;
    if (c < 0x80) { u = c; n = 1; }
    else if ((c >> 5) == 6) { u = c & 0x1f; n = 2; }
    else if ((c >> 4) == 14) { u = c & 0x0f; n = 3; }
    else { u = c & 0x07; n = 4; }
    for (int k = 1; k < n && i + k < s.size(); k++) u = (u << 6) | (s[i + k] & 0x3f);
    i += n;
    if (u >= 'A' && u <= 'Z') u += 32;
    if (u >= 0xFF21 && u <= 0xFF3A) u = u - 0xFF21 + 'a';  // 全角英字
    if (u >= 0xFF41 && u <= 0xFF5A) u = u - 0xFF41 + 'a';
    bool sep = u == ' ' || u == '\t' || u == '\n' || u == 0x3000 || u == 0x3001 || u == 0x3002 || u == 0xFF01 ||
               u == 0xFF1F || u == 0xFF0C || u == 0xFF0E || (u < 0x80 && !((u >= 'a' && u <= 'z') || (u >= '0' && u <= '9') || u == '\''));
    if (sep) { if (!cp.empty() && cp.back() != ' ') cp.push_back(' '); continue; }
    cp.push_back(u);
  }
  while (!cp.empty() && cp.back() == ' ') cp.pop_back();
  return cp;
}

inline uint32_t fnv(uint32_t h, uint32_t v) {
  for (int k = 0; k < 4; k++) { h ^= (v >> (8 * k)) & 255; h *= 16777619u; }
  return h;
}

// 文字 1-gram と 2-gram、3-gram をハッシュで VOCAB 個のバケツに。長い文は MAX_TOK で打ち切る。
inline std::vector<int> tokenize(const std::string& s) {
  std::vector<uint32_t> c = normalize(s);
  std::vector<int> ids;
  auto add = [&](uint32_t h) { if ((int)ids.size() < MAX_TOK) ids.push_back((int)(h % VOCAB)); };
  for (size_t i = 0; i < c.size(); i++) {
    if (c[i] != ' ') add(fnv(fnv(2166136261u, 1), c[i]));
    if (i + 1 < c.size()) add(fnv(fnv(fnv(2166136261u, 2), c[i]), c[i + 1]));
    if (i + 2 < c.size()) add(fnv(fnv(fnv(fnv(2166136261u, 3), c[i]), c[i + 1]), c[i + 2]));
  }
  if (ids.empty()) ids.push_back(0);
  return ids;
}

}  // namespace vd

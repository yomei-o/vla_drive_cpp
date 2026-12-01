// policy.hpp — VLA 本体の推論（C++、依存なし）。python/train.py の DrivePolicy と同じ計算。
//   画像 3x64x128 → conv x4 → fc 128 ─┐
//   指示文 → n-gram 埋め込みの平均 → 64 ─┴─ FiLM（γ, β）→ [h, 速度] → 64 → (舵角, 目標速度)
//   指示文側には「どの意図か」を当てる補助の頭もあり、画面に解釈として出す。
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include "lang.hpp"
#include "scene.hpp"

namespace vd {

struct Conv { int ci, co, k, st, pad; const float *w, *b; };
struct Lin { int ni, no; const float *w, *b; };

constexpr int EMB = 32, TXT = 64, HID = 128, HID2 = 64, SIG_TXT_IN = 768;

struct Policy {
  std::vector<float> buf;
  Conv c1, c2, c3, c4;
  Lin fc1, t1, gam, bet, cls, fc2, out;
  const float* emb = nullptr;
  bool ok = false;
  bool sig = false;  // true: 言葉側は SigLIP 2 の 768 次元を受け取る（版 2）
  // 指示文ごとのキャッシュ
  std::vector<float> g, b, logits;
  std::string cachedText;

  bool load(const void* data, size_t bytes) {
    ok = false;
    if (bytes < 12 || std::memcmp(data, "VLAD", 4) != 0) return false;
    uint32_t ver, n; std::memcpy(&ver, (const char*)data + 4, 4); std::memcpy(&n, (const char*)data + 8, 4);
    if ((ver != 1 && ver != 2) || bytes < 12 + (size_t)n * 4) return false;
    sig = ver == 2;
    buf.resize(n); std::memcpy(buf.data(), (const char*)data + 12, (size_t)n * 4);
    const float* p = buf.data();
    auto take = [&](size_t k) { const float* q = p; p += k; return q; };
    auto conv = [&](int ci, int co, int k, int st) { Conv c{ci, co, k, st, k / 2, nullptr, nullptr}; c.w = take((size_t)co * ci * k * k); c.b = take(co); return c; };
    auto lin = [&](int ni, int no) { Lin l{ni, no, nullptr, nullptr}; l.w = take((size_t)ni * no); l.b = take(no); return l; };
    c1 = conv(3, 24, 5, 2); c2 = conv(24, 32, 3, 2); c3 = conv(32, 48, 3, 2); c4 = conv(48, 64, 3, 1);
    fc1 = lin(64 * (CAM_H / 8) * (CAM_W / 8), HID);
    if (!sig) { emb = take((size_t)VOCAB * EMB); t1 = lin(EMB, TXT); }
    else { emb = nullptr; t1 = lin(SIG_TXT_IN, TXT); } gam = lin(TXT, HID); bet = lin(TXT, HID); cls = lin(TXT, N_INTENT);
    fc2 = lin(HID + 1, HID2); out = lin(HID2, 2);
    if ((size_t)(p - buf.data()) != n) return false;
    cachedText = "\x01";
    return ok = true;
  }
  static void conv(const Conv& c, const float* in, int H, int W, std::vector<float>& o, int& Ho, int& Wo) {
    Ho = (H + 2 * c.pad - c.k) / c.st + 1; Wo = (W + 2 * c.pad - c.k) / c.st + 1;
    o.assign((size_t)c.co * Ho * Wo, 0);
    for (int co = 0; co < c.co; co++) {
      float* op = &o[(size_t)co * Ho * Wo];
      for (int i = 0; i < Ho * Wo; i++) op[i] = c.b[co];
      for (int ci = 0; ci < c.ci; ci++) {
        const float* ip = in + (size_t)ci * H * W;
        const float* wp = c.w + ((size_t)co * c.ci + ci) * c.k * c.k;
        for (int ky = 0; ky < c.k; ky++)
          for (int kx = 0; kx < c.k; kx++) {
            float wv = wp[ky * c.k + kx];
            for (int y = 0; y < Ho; y++) {
              int iy = y * c.st + ky - c.pad;
              if (iy < 0 || iy >= H) continue;
              const float* row = ip + (size_t)iy * W;
              float* orow = op + (size_t)y * Wo;
              for (int x = 0; x < Wo; x++) {
                int ix = x * c.st + kx - c.pad;
                if (ix >= 0 && ix < W) orow[x] += wv * row[ix];
              }
            }
          }
      }
      for (int i = 0; i < Ho * Wo; i++) op[i] = op[i] > 0 ? op[i] : 0;
    }
  }
  static void linear(const Lin& l, const float* in, float* o, bool relu) {
    for (int j = 0; j < l.no; j++) {
      const float* w = l.w + (size_t)j * l.ni;
      float s = l.b[j];
      for (int i = 0; i < l.ni; i++) s += w[i] * in[i];
      o[j] = relu && s < 0 ? 0 : s;
    }
  }
  // 指示文 → γ, β と意図の確率
  void setText(const std::string& text) {
    if (text == cachedText) return;
    cachedText = text;
    if (sig) return;  // SigLIP 版は setTextVec を使う
    std::vector<int> ids = tokenize(text);
    float e[EMB] = {0}, t[TXT];
    for (int id : ids) for (int k = 0; k < EMB; k++) e[k] += emb[(size_t)id * EMB + k];
    for (int k = 0; k < EMB; k++) e[k] /= (float)ids.size();
    linear(t1, e, t, true);
    g.resize(HID); b.resize(HID); logits.resize(N_INTENT);
    linear(gam, t, g.data(), false); linear(bet, t, b.data(), false); linear(cls, t, logits.data(), false);
  }
  // SigLIP 版: 正規化済みの 768 次元から γ, β と意図
  void setTextVec(const float* v, const std::string& key) {
    cachedText = key;
    float t[TXT];
    linear(t1, v, t, true);
    g.resize(HID); b.resize(HID); logits.resize(N_INTENT);
    linear(gam, t, g.data(), false); linear(bet, t, b.data(), false); linear(cls, t, logits.data(), false);
  }
  std::vector<float> intentProbs() const {
    std::vector<float> p(N_INTENT);
    float m = -1e30f, s = 0;
    for (float v : logits) m = std::max(m, v);
    for (int i = 0; i < N_INTENT; i++) s += p[i] = std::exp(logits[i] - m);
    for (auto& v : p) v /= s;
    return p;
  }
  // img: CAM_H x CAM_W x RGB uint8
  void act(const uint8_t* img, float speed, float& steer, float& vt) {
    std::vector<float> x((size_t)3 * CAM_H * CAM_W), a, bb;
    for (int y = 0; y < CAM_H; y++)
      for (int xx = 0; xx < CAM_W; xx++)
        for (int c = 0; c < 3; c++) x[(size_t)c * CAM_H * CAM_W + y * CAM_W + xx] = img[(y * CAM_W + xx) * 3 + c] / 255.f - 0.5f;
    int H = CAM_H, W = CAM_W, Ho, Wo;
    conv(c1, x.data(), H, W, a, Ho, Wo); H = Ho; W = Wo;
    conv(c2, a.data(), H, W, bb, Ho, Wo); H = Ho; W = Wo;
    conv(c3, bb.data(), H, W, a, Ho, Wo); H = Ho; W = Wo;
    conv(c4, a.data(), H, W, bb, Ho, Wo);
    float h[HID + 1], h2[HID2], o[2];
    linear(fc1, bb.data(), h, true);
    for (int k = 0; k < HID; k++) h[k] = h[k] * (1 + g[k]) + b[k];
    h[HID] = speed / 20.f;
    linear(fc2, h, h2, true);
    linear(out, h2, o, false);
    steer = o[0] * 0.5f; vt = o[1] * 20.f;
  }
};

}  // namespace vd

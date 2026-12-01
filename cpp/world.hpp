// world.hpp — コース、車の運動、他車（NPC）、お手本の運転手（エキスパート）。
// 座標: Y が上、地面は X-Z 平面。向き h の車の前方は (cos h, sin h)、左は (sin h, -cos h)。
// 日本の道路と同じ左側通行: 左車線が走行車線、右車線が追い越し車線。全車が同じ向きに周回する。
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace vd {

constexpr float PI = 3.14159265358979f;

struct Rng {  // 環境に依存しない乱数（学習データの再現性のため std の分布は使わない）
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { next(); next(); }
  uint32_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32);
  }
  float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  float uni(float a, float b) { return a + (b - a) * uni(); }
  int irange(int n) { return (int)(uni() * n) % n; }
  float normal() {
    float u = std::max(uni(), 1e-7f), v = uni();
    return std::sqrt(-2.0f * std::log(u)) * std::cos(2 * PI * v);
  }
};

struct V2 { float x, z; };
inline V2 operator+(V2 a, V2 b) { return {a.x + b.x, a.z + b.z}; }
inline V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.z - b.z}; }
inline V2 operator*(V2 a, float k) { return {a.x * k, a.z * k}; }
inline float dot(V2 a, V2 b) { return a.x * b.x + a.z * b.z; }
inline float len(V2 a) { return std::sqrt(dot(a, a)); }
inline V2 leftOf(V2 f) { return {f.z, -f.x}; }

constexpr float LANE_W = 3.5f;
constexpr float ROAD_HALF = LANE_W;          // 2 車線で幅 7 m
constexpr float LANE_L = +LANE_W * 0.5f;     // 左車線の中心（中心線から左へ +1.75 m）
constexpr float LANE_R = -LANE_W * 0.5f;

// ---------------------------------------------------------------- コース
struct Track {
  std::vector<V2> p, t, n;  // 中心線の点、単位接線、左向き法線（1 m 間隔ぐらい）
  std::vector<float> kappa;
  float L = 0, ds = 1;
  int N = 0;
  uint32_t seed = 0;

  // 極座標 r(θ) = R0 (1 + Σ a_k sin(kθ+φ_k)) の閉じたコース。急すぎるカーブは作り直す。
  void build(uint32_t sd) {
    seed = sd;
    Rng r(sd * 7919u + 17u);
    for (int attempt = 0; attempt < 100; attempt++) {
      float R0 = r.uni(150, 210);
      float a[5], ph[5];
      for (int k = 0; k < 5; k++) { a[k] = r.uni(0, 1) * (k < 2 ? 0.16f : k < 4 ? 0.07f : 0.03f); ph[k] = r.uni(0, 2 * PI); }
      const int M = 8192;
      std::vector<V2> q(M + 1);
      for (int i = 0; i <= M; i++) {
        float th = 2 * PI * i / M, rr = 1;
        for (int k = 0; k < 5; k++) rr += a[k] * std::sin((k + 2) * th + ph[k]);
        q[i] = {R0 * rr * std::cos(th), R0 * rr * std::sin(th)};
      }
      std::vector<float> cum(M + 1, 0);
      for (int i = 1; i <= M; i++) cum[i] = cum[i - 1] + len(q[i] - q[i - 1]);
      L = cum[M]; N = (int)std::floor(L); ds = L / N;
      p.assign(N, {}); t.assign(N, {}); n.assign(N, {}); kappa.assign(N, 0);
      int j = 0;
      for (int i = 0; i < N; i++) {
        float s = i * ds;
        while (cum[j + 1] < s) j++;
        float f = (s - cum[j]) / std::max(1e-6f, cum[j + 1] - cum[j]);
        p[i] = q[j] + (q[j + 1] - q[j]) * f;
      }
      float kmax = 0;
      for (int i = 0; i < N; i++) {
        V2 d = p[(i + 1) % N] - p[(i + N - 1) % N];
        t[i] = d * (1.0f / len(d)); n[i] = leftOf(t[i]);
      }
      for (int i = 0; i < N; i++) {
        V2 a1 = t[i], a2 = t[(i + 1) % N];
        float cr = a1.x * a2.z - a1.z * a2.x;
        kappa[i] = -cr / ds;  // 正 = 左カーブ
        kmax = std::max(kmax, std::fabs(kappa[i]));
      }
      if (kmax < 1.0f / 32) return;
    }
  }
  float wrap(float s) const { s = std::fmod(s, L); return s < 0 ? s + L : s; }
  float diff(float a, float b) const {  // a - b を [-L/2, L/2) に
    float d = std::fmod(a - b, L);
    if (d < -L / 2) d += L; else if (d >= L / 2) d -= L;
    return d;
  }
  void frame(float s, V2& pos, V2& tan, V2& nor) const {
    s = wrap(s);
    int i = (int)(s / ds) % N, k = (i + 1) % N;
    float f = s / ds - (int)(s / ds);
    pos = p[i] + (p[k] - p[i]) * f;
    tan = t[i] * (1 - f) + t[k] * f; tan = tan * (1.0f / len(tan));
    nor = leftOf(tan);
  }
  V2 at(float s, float d) const { V2 a, b, c; frame(s, a, b, c); return a + c * d; }
  float headingAt(float s) const { V2 a, b, c; frame(s, a, b, c); return std::atan2(b.z, b.x); }
  float curvAt(float s) const { return kappa[(int)(wrap(s) / ds) % N]; }
  // 点 P の (s, d)。hint >= 0 ならその近くだけ探す。
  void project(V2 P, float& s, float& d, int hint = -1) const {
    int best = 0; float bd = 1e30f;
    if (hint < 0) {
      for (int i = 0; i < N; i++) { float q = dot(P - p[i], P - p[i]); if (q < bd) { bd = q; best = i; } }
    } else {
      for (int k = -40; k <= 40; k++) {
        int i = ((hint + k) % N + N) % N;
        float q = dot(P - p[i], P - p[i]);
        if (q < bd) { bd = q; best = i; }
      }
    }
    float along = dot(P - p[best], t[best]);
    s = wrap(best * ds + along);
    V2 pos, tan, nor; frame(s, pos, tan, nor);
    d = dot(P - pos, nor);
  }
};

// ---------------------------------------------------------------- 車
constexpr float WHEELBASE = 2.7f;
constexpr float MAX_STEER = 0.5f;
constexpr float CAR_LEN = 4.3f, CAR_WID = 1.75f;

struct Car {
  float x = 0, z = 0, h = 0, v = 0, steer = 0;
  float s = 0, d = 0;  // コース座標（毎ステップ射影し直す）
  V2 pos() const { return {x, z}; }
  V2 fwd() const { return {std::cos(h), std::sin(h)}; }
};

struct Npc {
  float s, d, v, vdes;
  uint32_t color;
  int lane;  // 0 = 左, 1 = 右（NPC は車線を変えない）
};

// ---------------------------------------------------------------- 指示の意味（エキスパートが従う「正解」）
enum Intent { KEEP_LEFT = 0, KEEP_RIGHT, SLOW, OVERTAKE, STOP, N_INTENT };
inline const char* intentName(int i) {
  static const char* nm[] = {"左車線キープ", "右車線キープ", "ゆっくり", "追い越し・急ぐ", "停止"};
  return (i >= 0 && i < N_INTENT) ? nm[i] : "?";
}
struct IntentSpec { int lane; float vdes; bool overtake; };
inline IntentSpec spec(int it) {
  switch (it) {
    case KEEP_RIGHT: return {1, 13, false};
    case SLOW:       return {0, 7, false};
    case OVERTAKE:   return {0, 20, true};
    case STOP:       return {0, 0, false};
    default:         return {0, 13, false};
  }
}

// ---------------------------------------------------------------- 世界
struct World {
  Track track;
  Car ego;
  std::vector<Npc> npc;
  float time = 0;
  int egoHint = -1;
  bool collided = false, offroad = false;

  void reset(uint32_t trackSeed, uint32_t sceneSeed, int nNpc, int startLane, float startV) {
    if (track.N == 0 || track.seed != trackSeed) track.build(trackSeed);
    Rng r(sceneSeed * 2654435761u + 99u);
    float s0 = r.uni(0, track.L);
    float d0 = (startLane ? LANE_R : LANE_L) + r.uni(-0.4f, 0.4f);
    V2 P = track.at(s0, d0);
    ego = Car{};
    ego.x = P.x; ego.z = P.z; ego.h = track.headingAt(s0) + r.uni(-0.05f, 0.05f);
    ego.v = startV; ego.s = s0; ego.d = d0;
    egoHint = -1; updateEgoFrenet();
    npc.clear();
    static const uint32_t pal[] = {0x2a6fd6, 0xe8e8e8, 0x303030, 0x3fa34d, 0xe0b020, 0x8a5cc8, 0x20a0b0, 0xb06030, 0x9aa4ad};
    for (int i = 0; i < nNpc; i++) {
      Npc c;
      for (int tries = 0; tries < 50; tries++) {
        c.lane = r.uni() < 0.62f ? 0 : 1;
        c.s = r.uni(0, track.L);
        bool ok = std::fabs(track.diff(c.s, s0)) > 25;
        for (auto& o : npc) if (o.lane == c.lane && std::fabs(track.diff(c.s, o.s)) < 15) ok = false;
        if (ok) break;
      }
      c.d = c.lane ? LANE_R : LANE_L;
      c.vdes = c.lane ? r.uni(7, 12) : r.uni(5, 10.5f);
      c.v = c.vdes;
      c.color = pal[r.irange(9)];
      npc.push_back(c);
    }
  }
  void updateEgoFrenet() {
    track.project(ego.pos(), ego.s, ego.d, egoHint);
    egoHint = (int)(ego.s / track.ds) % track.N;
  }
  // 目標の舵角と速度で 1 ステップ進める
  void step(float steerCmd, float vCmd, float dt) {
    steerCmd = std::clamp(steerCmd, -MAX_STEER, MAX_STEER);
    float maxd = 1.2f * dt;
    ego.steer += std::clamp(steerCmd - ego.steer, -maxd, maxd);
    float acc = std::clamp(1.5f * (std::max(0.f, vCmd) - ego.v), -7.0f, 3.5f);
    ego.v = std::max(0.f, ego.v + acc * dt);
    float hd = -ego.v * std::tan(ego.steer) / WHEELBASE;
    ego.h += hd * dt;
    ego.x += std::cos(ego.h) * ego.v * dt;
    ego.z += std::sin(ego.h) * ego.v * dt;
    updateEgoFrenet();
    // NPC: 同じ車線の前の車について行く
    for (auto& c : npc) {
      float vt = c.vdes;
      for (auto& o : npc) {
        if (&o == &c || o.lane != c.lane) continue;
        float g = track.diff(o.s, c.s);
        if (g > 0 && g < 50) vt = std::min(vt, std::max(0.f, o.v + 0.5f * (g - CAR_LEN - (6 + 1.0f * o.v))));
      }
      // 自車が同じ車線のすぐ前にいれば NPC もぶつからないよう減速する（後ろから追突はしない）
      if (std::fabs(ego.d - c.d) < 2.2f) {
        float g = track.diff(ego.s, c.s);
        if (g > 0 && g < 40) vt = std::min(vt, std::max(0.f, ego.v + 0.5f * (g - CAR_LEN - (4 + 0.6f * ego.v))));
      }
      float a = std::clamp(1.2f * (vt - c.v), -6.0f, 2.0f);
      c.v = std::max(0.f, c.v + a * dt);
      c.s = track.wrap(c.s + c.v * dt);
    }
    time += dt;
    for (auto& c : npc)
      if (std::fabs(track.diff(c.s, ego.s)) < CAR_LEN - 0.1f && std::fabs(c.d - ego.d) < CAR_WID + 0.05f) collided = true;
    if (std::fabs(ego.d) > ROAD_HALF + 0.2f) offroad = true;
  }
};

// ---------------------------------------------------------------- お手本の運転手
// コースと他車の正確な位置を知っている。VLA はこれを画像と言葉だけから真似する。
struct Expert {
  int lane = 0;        // 今いたい車線
  float dTarget = LANE_L;  // 横位置の目標（車線変更をなめらかにする）
  bool init = false;

  bool laneClear(const World& w, int ln, float back, float fwd) const {
    for (auto& c : w.npc) {
      if (c.lane != ln) continue;
      float g = w.track.diff(c.s, w.ego.s);
      if (g > -back && g < fwd) return false;
    }
    return true;
  }
  // 前の車（自車の横位置と重なる車線にいるもの）の距離と速度
  bool leader(const World& w, float& gap, float& vl) const {
    gap = 1e9f; bool f = false;
    for (auto& c : w.npc) {
      if (std::fabs(c.d - w.ego.d) > 2.6f) continue;
      float g = w.track.diff(c.s, w.ego.s);
      if (g > 0 && g < 70 && g < gap) { gap = g; vl = c.v; f = true; }
    }
    return f;
  }
  void act(const World& w, int intent, float dt, float& steerOut, float& vOut) {
    IntentSpec sp = spec(intent);
    if (!init) { lane = std::fabs(w.ego.d - LANE_R) < std::fabs(w.ego.d - LANE_L) ? 1 : 0; dTarget = w.ego.d; init = true; }
    if (!sp.overtake) lane = sp.lane;
    else {
      float g, vl;
      if (lane == 0) {
        bool lead = false;
        for (auto& c : w.npc) {
          if (c.lane != 0) continue;
          float gg = w.track.diff(c.s, w.ego.s);
          if (gg > 0 && gg < 40 && c.v < sp.vdes - 1) lead = true;
        }
        if (lead && laneClear(w, 1, 12, 35)) lane = 1;
      } else if (laneClear(w, 0, 3, 30)) lane = 0;
      (void)g; (void)vl;
    }
    float dl = lane ? LANE_R : LANE_L;
    float rate = 1.6f * dt;
    dTarget += std::clamp(dl - dTarget, -rate, rate);
    // 速度: 指示の速度、カーブでは控えめ、前の車がいれば車間をとる
    float v = sp.vdes;
    float kAhead = 0;
    for (float a = 0; a <= 40; a += 5) kAhead = std::max(kAhead, std::fabs(w.track.curvAt(w.ego.s + a)));
    if (kAhead > 1e-4f) v = std::min(v, std::sqrt(3.5f / kAhead));
    float gap, vl;
    if (leader(w, gap, vl)) v = std::min(v, std::max(0.f, vl + 0.6f * (gap - CAR_LEN - (6 + 1.0f * vl))));
    vOut = v;
    // 舵: pure pursuit
    float Ld = 6 + 0.45f * w.ego.v;
    V2 T = w.track.at(w.ego.s + Ld, dTarget);
    V2 rel = T - w.ego.pos(), f = w.ego.fwd(), l = leftOf(f);
    float a = dot(rel, f), b = dot(rel, l);
    float k = 2 * b / std::max(1.0f, a * a + b * b);
    steerOut = std::clamp(std::atan(WHEELBASE * k), -MAX_STEER, MAX_STEER);
  }
};

}  // namespace vd

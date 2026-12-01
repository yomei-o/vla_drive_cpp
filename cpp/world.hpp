// world.hpp — コース、交差点・横断歩道・信号、車の運動、他車（NPC）、歩行者、お手本の運転手（エキスパート）。
// 座標: Y が上、地面は X-Z 平面。向き h の車の前方は (cos h, sin h)、左は (sin h, -cos h)。
// 日本の道路と同じ左側通行: 左車線が走行車線、右車線が追い越し車線。周回コースの車は全部同じ向きに走る。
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
constexpr float WHEELBASE = 2.7f;
constexpr float MAX_STEER = 0.5f;
constexpr float CAR_LEN = 4.3f, CAR_WID = 1.75f;
constexpr float HALF_LEN = CAR_LEN * 0.5f;

// ---------------------------------------------------------------- 信号
// 1 周期 34 秒。本線: 青 0-14, 黄 14-17, 赤 17-34。横道: 青 19-29, 黄 29-32, ほかは赤（17-19, 32-34 は全赤）。
// 本線を渡る横断歩道の歩行者用: 青 19-29（横道と同じ）、29-31 は点滅（渡り始めない）。
enum Sig { GREEN = 0, YELLOW, RED };
constexpr float CYCLE = 34;
inline Sig mainLight(float ph) { return ph < 14 ? GREEN : ph < 17 ? YELLOW : RED; }
inline Sig crossLight(float ph) { return (ph >= 19 && ph < 29) ? GREEN : (ph >= 29 && ph < 32) ? YELLOW : RED; }
inline bool pedWalk(float ph) { return ph >= 19 && ph < 27; }

// ---------------------------------------------------------------- コース
enum CrossType { CW_PLAIN = 0, CW_SIGNAL, INTERSECTION };
struct Crossing {
  int type;
  float s;            // 中心
  float cwA, cwB;     // 横断歩道（本線の s の範囲）
  float stopS;        // 本線の停止線
  float sigS;         // 信号機の位置
  float offset;       // 信号の位相のずれ
  V2 c, dir;          // 交差点の中心と横道の向き
  float uNeg, uPos;   // 横道の長さ（中心からそれぞれの側へ）
  bool signal() const { return type != CW_PLAIN; }
};

struct Track {
  std::vector<V2> p, t, n;  // 中心線の点、単位接線、左向き法線（1 m 間隔ぐらい）
  std::vector<float> kappa;
  std::vector<Crossing> cross;
  float L = 0, ds = 1;
  int N = 0;
  uint32_t seed = ~0u;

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
      if (kmax < 1.0f / 32) break;
    }
    buildCrossings(r);
  }
  // まっすぐに近い場所に 4〜6 か所。横道を引けるところは交差点に、引けなければ横断歩道に。
  void buildCrossings(Rng& r) {
    cross.clear();
    int want = 4 + r.irange(3);
    for (int tries = 0; tries < 400 && (int)cross.size() < want; tries++) {
      float s = r.uni(0, L);
      float km = 0;
      for (float a = -45; a <= 45; a += 3) km = std::max(km, std::fabs(curvAt(s + a)));
      if (km > 1.0f / 120) continue;
      bool ok = true;
      for (auto& c : cross) if (std::fabs(diff(c.s, s)) < 130) ok = false;
      if (!ok) continue;
      Crossing c{};
      c.s = s; c.offset = r.uni(0, CYCLE);
      V2 pos, tan, nor; frame(s, pos, tan, nor);
      c.c = pos; c.dir = nor;  // 横道は本線の左から右へ向く向きを +u とする
      // 横道をどこまで延ばせるか（コースの別の区間に近づいたら止める）
      auto reach = [&](float sign) {
        float u = 8;
        for (; u < 160; u += 2) {
          V2 P = pos + nor * (sign * u);
          float ss, dd; project(P, ss, dd);
          if (std::fabs(diff(ss, s)) > 30 && std::fabs(dd) < 16) break;
        }
        return u - 10;
      };
      float a = reach(+1), b = reach(-1);
      float pick = r.uni();
      if (a > 50 && b > 50 && pick < 0.6f) {
        c.type = INTERSECTION; c.uNeg = b; c.uPos = a;
        c.cwA = s - 9; c.cwB = s - 5; c.stopS = s - 10.5f; c.sigS = s + 9;
      } else {
        c.type = pick < 0.8f ? CW_SIGNAL : CW_PLAIN;
        c.cwA = s - 2; c.cwB = s + 2; c.stopS = s - 3.5f; c.sigS = s + 13;
      }
      cross.push_back(c);
    }
    std::sort(cross.begin(), cross.end(), [](const Crossing& x, const Crossing& y) { return x.s < y.s; });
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

// ---------------------------------------------------------------- 動くもの
struct Car {
  float x = 0, z = 0, h = 0, v = 0, steer = 0;
  float s = 0, d = 0;  // コース座標（毎ステップ射影し直す）
  V2 pos() const { return {x, z}; }
  V2 fwd() const { return {std::cos(h), std::sin(h)}; }
};

struct Npc {  // 本線の他車（車線は変えない）
  float s, d, v, vdes;
  uint32_t color;
  int lane;  // 0 = 左, 1 = 右
};

struct XCar {  // 横道の車
  int k;          // どの交差点か
  int dir;        // +1: u が増える向き, -1: 減る向き
  float u, v, vdes, wait;
  uint32_t color;
  bool active;
};

struct Ped {  // 歩行者。歩道で待ち、渡り、向こうでまた待つ、をくり返す
  int k;
  float s, d, speed, wait;
  int dir;        // 渡る向き（+1 = d が増える向き）
  bool crossing;
  uint32_t color;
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

// 2 台の車（中心 a, 向き fa / b, fb）が重なっているか。車体を 3 つの円で近似する。
inline bool carsHit(V2 a, V2 fa, V2 b, V2 fb, float rb = 0.9f, float spanB = 1.4f) {
  for (int i = -1; i <= 1; i++)
    for (int j = -1; j <= 1; j++) {
      V2 pa = a + fa * (1.4f * i), pb = b + fb * (spanB * j);
      float r = 0.9f + rb;
      if (dot(pa - pb, pa - pb) < r * r) return true;
    }
  return false;
}

// ---------------------------------------------------------------- 世界
struct World {
  Track track;
  Car ego;
  std::vector<Npc> npc;
  std::vector<XCar> xcar;
  std::vector<Ped> ped;
  float time = 0;
  int egoHint = -1;
  bool collided = false, offroad = false;
  int crashKind = 0;  // 1 本線の車, 2 横道の車, 3 歩行者
  int redRuns = 0;

  float phase(const Crossing& c) const { float p = std::fmod(time + c.offset, CYCLE); return p < 0 ? p + CYCLE : p; }
  Sig lightOf(int k) const { return mainLight(phase(track.cross[k])); }

  void reset(uint32_t trackSeed, uint32_t sceneSeed, int nNpc, int startLane, float startV, int nPed = 10, bool crossTraffic = true) {
    if (track.N == 0 || track.seed != trackSeed) track.build(trackSeed);
    Rng r(sceneSeed * 2654435761u + 99u);
    time = r.uni(0, CYCLE);
    collided = offroad = false; redRuns = 0; crashKind = 0;
    float s0 = 0;
    for (int tries = 0; tries < 50; tries++) {  // 交差点の中や停止線の直前からは始めない
      s0 = r.uni(0, track.L);
      bool ok = true;
      for (auto& c : track.cross) { float g = track.diff(c.s, s0); if (g > -15 && g < 40) ok = false; }
      if (ok) break;
    }
    float d0 = (startLane ? LANE_R : LANE_L) + r.uni(-0.4f, 0.4f);
    V2 P = track.at(s0, d0);
    ego = Car{};
    ego.x = P.x; ego.z = P.z; ego.h = track.headingAt(s0) + r.uni(-0.05f, 0.05f);
    ego.v = startV; ego.s = s0; ego.d = d0;
    egoHint = -1; updateEgoFrenet();
    static const uint32_t pal[] = {0x2a6fd6, 0xe8e8e8, 0x303030, 0x3fa34d, 0xe0b020, 0x8a5cc8, 0x20a0b0, 0xb06030, 0x9aa4ad};
    npc.clear();
    for (int i = 0; i < nNpc; i++) {
      Npc c;
      for (int tries = 0; tries < 50; tries++) {
        c.lane = r.uni() < 0.62f ? 0 : 1;
        c.s = r.uni(0, track.L);
        bool ok = std::fabs(track.diff(c.s, s0)) > 25;
        for (auto& o : npc) if (o.lane == c.lane && std::fabs(track.diff(c.s, o.s)) < 15) ok = false;
        for (auto& x : track.cross) if (std::fabs(track.diff(x.s, c.s)) < 14) ok = false;
        if (ok) break;
      }
      c.d = c.lane ? LANE_R : LANE_L;
      c.vdes = c.lane ? r.uni(7, 12) : r.uni(5, 10.5f);
      c.v = c.vdes;
      c.color = pal[r.irange(9)];
      npc.push_back(c);
    }
    xcar.clear();
    if (crossTraffic)
      for (int k = 0; k < (int)track.cross.size(); k++) {
        if (track.cross[k].type != INTERSECTION) continue;
        for (int dir : {1, -1})
          for (int i = 0; i < 3; i++) {
            XCar x{k, dir, 0, 0, r.uni(7, 11), r.uni(0, 25), pal[r.irange(9)], false};
            xcar.push_back(x);
          }
      }
    ped.clear();
    static const uint32_t cloth[] = {0xe04040, 0xf0c020, 0x3070e0, 0x40b060, 0xf080b0, 0xffffff, 0xff8020, 0x9050d0};
    for (int i = 0; i < nPed && !track.cross.empty(); i++) {
      Ped p;
      p.k = r.irange((int)track.cross.size());
      const Crossing& c = track.cross[p.k];
      p.s = r.uni(c.cwA + 0.6f, c.cwB - 0.6f);
      p.dir = r.uni() < 0.5f ? 1 : -1;
      p.d = -p.dir * (ROAD_HALF + 1.6f);
      p.speed = r.uni(1.1f, 1.6f); p.wait = r.uni(0, 15); p.crossing = false;
      p.color = cloth[r.irange(8)];
      ped.push_back(p);
    }
  }
  void updateEgoFrenet() {
    track.project(ego.pos(), ego.s, ego.d, egoHint);
    egoHint = (int)(ego.s / track.ds) % track.N;
  }
  // 横道の車の位置と向き
  V2 xcarPos(const XCar& x) const {
    const Crossing& c = track.cross[x.k];
    V2 f = c.dir * (float)x.dir;
    return c.c + c.dir * x.u + leftOf(f) * LANE_L;
  }
  V2 xcarFwd(const XCar& x) const { return track.cross[x.k].dir * (float)x.dir; }
  V2 pedPos(const Ped& p) const { return track.at(p.s, p.d); }

  // 本線の車が停止線・横断歩道でどこまでの速度にすべきか（先頭位置 sFront、今の速度 v）
  float crossingCap(float sFront, float v, bool* wantStop = nullptr) const {
    float cap = 1e9f;
    for (int k = 0; k < (int)track.cross.size(); k++) {
      const Crossing& c = track.cross[k];
      float g = track.diff(c.stopS, sFront);
      if (g < -0.5f || g > 90) continue;
      bool stop = false;
      if (c.signal()) {
        Sig l = lightOf(k);
        if (l == RED) stop = true;
        else if (l == YELLOW && g > v * v / 8.0f + 1.0f) stop = true;
      }
      for (auto& p : ped) if (p.k == k && p.crossing) stop = true;
      if (stop) {
        cap = std::min(cap, std::sqrt(2 * 3.0f * std::max(0.f, g - 2.0f)));
        if (wantStop && g < 30) *wantStop = true;
      }
      if (c.type == CW_PLAIN && g < 45) cap = std::min(cap, 9.0f);  // 信号のない横断歩道の手前は控えめに
    }
    return cap;
  }
  bool nearCrossing(float s, float back, float fwd) const {
    for (auto& c : track.cross) { float g = track.diff(c.stopS, s); if (g > -back && g < fwd) return true; }
    return false;
  }

  // 目標の舵角と速度で 1 ステップ進める
  void step(float steerCmd, float vCmd, float dt) {
    steerCmd = std::clamp(steerCmd, -MAX_STEER, MAX_STEER);
    float maxd = 1.2f * dt;
    ego.steer += std::clamp(steerCmd - ego.steer, -maxd, maxd);
    float acc = std::clamp(4.0f * (std::max(0.f, vCmd) - ego.v), -7.0f, 3.5f);
    ego.v = std::max(0.f, ego.v + acc * dt);
    float hd = -ego.v * std::tan(ego.steer) / WHEELBASE;
    float sFrontOld = ego.s + HALF_LEN;
    ego.h += hd * dt;
    ego.x += std::cos(ego.h) * ego.v * dt;
    ego.z += std::sin(ego.h) * ego.v * dt;
    updateEgoFrenet();
    // 信号無視の判定: 赤のあいだに車の先頭が停止線を越えた
    for (int k = 0; k < (int)track.cross.size(); k++) {
      const Crossing& c = track.cross[k];
      if (!c.signal()) continue;
      float g0 = track.diff(c.stopS, sFrontOld), g1 = track.diff(c.stopS, ego.s + HALF_LEN);
      if (g0 > 0 && g1 <= 0 && lightOf(k) == RED) redRuns++;
    }
    // 本線の NPC
    for (auto& c : npc) {
      float vt = c.vdes;
      for (auto& o : npc) {
        if (&o == &c || o.lane != c.lane) continue;
        float g = track.diff(o.s, c.s);
        if (g > 0 && g < 50) vt = std::min(vt, std::max(0.f, o.v + 0.5f * (g - CAR_LEN - (5 + 1.0f * o.v))));
      }
      if (std::fabs(ego.d - c.d) < 2.2f) {  // 自車がすぐ前にいれば NPC も減速する（後ろから追突はしない）
        float g = track.diff(ego.s, c.s);
        if (g > 0 && g < 40) vt = std::min(vt, std::max(0.f, ego.v + 0.5f * (g - CAR_LEN - (3 + 0.6f * ego.v))));
      }
      vt = std::min(vt, crossingCap(c.s + HALF_LEN, c.v));
      float a = std::clamp(4.0f * (vt - c.v), -6.0f, 2.0f);
      c.v = std::max(0.f, c.v + a * dt);
      c.s = track.wrap(c.s + c.v * dt);
    }
    // 横道の車
    for (auto& x : xcar) {
      const Crossing& c = track.cross[x.k];
      float uStart = x.dir > 0 ? -c.uNeg : c.uPos, uEnd = x.dir > 0 ? c.uPos : -c.uNeg;
      if (!x.active) {
        x.wait -= dt;
        if (x.wait > 0) continue;
        bool clear = true;
        for (auto& o : xcar) if (&o != &x && o.active && o.k == x.k && o.dir == x.dir && std::fabs(o.u - uStart) < 14) clear = false;
        if (!clear) { x.wait = 1; continue; }
        x.active = true; x.u = uStart; x.v = x.vdes;
      }
      float pos = x.dir * x.u;  // 進む向きに増える座標。交差点の中心が 0
      float vt = x.vdes;
      for (auto& o : xcar) {
        if (&o == &x || !o.active || o.k != x.k || o.dir != x.dir) continue;
        float g = o.dir * o.u - pos;
        if (g > 0 && g < 50) vt = std::min(vt, std::max(0.f, o.v + 0.5f * (g - CAR_LEN - (4 + 1.0f * o.v))));
      }
      float g = -(ROAD_HALF + 3.0f) - (pos + HALF_LEN);
      if (g > -0.5f) {
        Sig l = crossLight(phase(c));
        if (l == RED || (l == YELLOW && g > x.v * x.v / 8.0f + 1.0f)) vt = std::min(vt, std::sqrt(2 * 3.0f * std::max(0.f, g - 2.0f)));
      }
      float a = std::clamp(4.0f * (vt - x.v), -6.0f, 2.0f);
      x.v = std::max(0.f, x.v + a * dt);
      x.u += x.dir * x.v * dt;
      if (x.dir * (x.u - uEnd) > 0) { x.active = false; x.wait = 3 + 20 * std::fabs(std::sin(time * 12.9898f + x.k * 7 + x.dir)); }
    }
    // 歩行者
    for (auto& p : ped) {
      const Crossing& c = track.cross[p.k];
      if (!p.crossing) {
        p.wait -= dt;
        if (p.wait > 0) continue;
        bool go;
        if (c.signal()) go = pedWalk(phase(c));
        else {  // 信号がなければ、近づいている車がいないときだけ渡る
          go = true;
          auto close = [&](float s, float v) { float g = track.diff(c.cwA, s + HALF_LEN); return g > -6 && g < std::max(18.f, 3.0f * v); };
          if (close(ego.s, ego.v)) go = false;
          for (auto& o : npc) if (close(o.s, o.v)) go = false;
        }
        if (go) p.crossing = true;
        continue;
      }
      p.d += p.dir * p.speed * dt;
      if (p.dir * p.d > ROAD_HALF + 1.6f) {
        p.crossing = false; p.dir = -p.dir;
        p.wait = 4 + 14 * std::fabs(std::sin(time * 3.17f + p.s));
      }
    }
    time += dt;
    // ぶつかったか
    for (auto& c : npc)
      if (std::fabs(track.diff(c.s, ego.s)) < CAR_LEN - 0.1f && std::fabs(c.d - ego.d) < CAR_WID + 0.05f) { collided = true; crashKind = 1; }
    for (auto& x : xcar)
      if (x.active && dot(xcarPos(x) - ego.pos(), xcarPos(x) - ego.pos()) < 49 && carsHit(ego.pos(), ego.fwd(), xcarPos(x), xcarFwd(x))) { collided = true; crashKind = 2; }
    for (auto& p : ped) {
      V2 q = pedPos(p);
      if (dot(q - ego.pos(), q - ego.pos()) < 16 && carsHit(ego.pos(), ego.fwd(), q, {1, 0}, 0.35f, 0)) { collided = true; crashKind = 3; }
    }
    if (std::fabs(ego.d) > ROAD_HALF + 0.2f) {
      // 交差点の中は横道があるので、はみ出しとはしない（ただし大きく外れたら別）
      bool inBox = false;
      for (auto& c : track.cross) if (c.type == INTERSECTION && std::fabs(track.diff(ego.s, c.s)) < ROAD_HALF) inBox = true;
      if (!inBox || std::fabs(ego.d) > ROAD_HALF + 3) offroad = true;
    }
  }
};

// ---------------------------------------------------------------- お手本の運転手
// コース、信号、他車と歩行者の正確な位置を知っている。VLA はこれを画像と言葉だけから真似する。
struct Expert {
  int lane = 0;            // 今いたい車線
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
    // 交差点・横断歩道の近くでは車線変更しない（日本の交通ルールと同じ）
    bool noChange = w.nearCrossing(w.ego.s + HALF_LEN, 12, 35);
    if (!sp.overtake) { if (!noChange) lane = sp.lane; }
    else if (!noChange) {
      if (lane == 0) {
        bool lead = false;
        for (auto& c : w.npc) {
          if (c.lane != 0) continue;
          float gg = w.track.diff(c.s, w.ego.s);
          if (gg > 0 && gg < 40 && c.v < sp.vdes - 1) lead = true;
        }
        if (lead && laneClear(w, 1, 12, 35)) lane = 1;
      } else if (laneClear(w, 0, 3, 30)) lane = 0;
    }
    float dl = lane ? LANE_R : LANE_L;
    float rate = 1.6f * dt;
    dTarget += std::clamp(dl - dTarget, -rate, rate);
    // 速度: 指示の速度、カーブでは控えめ、前の車がいれば車間をとる、信号と歩行者で止まる
    float v = sp.vdes;
    float kAhead = 0;
    for (float a = 0; a <= 40; a += 5) kAhead = std::max(kAhead, std::fabs(w.track.curvAt(w.ego.s + a)));
    if (kAhead > 1e-4f) v = std::min(v, std::sqrt(3.5f / kAhead));
    float gap, vl;
    if (leader(w, gap, vl)) v = std::min(v, std::max(0.f, vl + 0.6f * (gap - CAR_LEN - (4 + 1.0f * vl))));
    v = std::min(v, w.crossingCap(w.ego.s + HALF_LEN, w.ego.v));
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

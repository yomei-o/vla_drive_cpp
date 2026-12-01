// scene.hpp — 景色（コース、交差点、横断歩道、信号機、車、歩行者、木、建物）の組み立てとカメラ。
#pragma once
#include "render.hpp"

namespace vd {

struct SceneDeco { std::vector<V3> trees; std::vector<V3> bld; uint32_t trackSeed = ~0u; };

// 点が横道の近くか
inline bool nearCrossRoad(const Track& tr, V2 P, float margin) {
  for (auto& c : tr.cross) {
    if (c.type != INTERSECTION) continue;
    V2 r = P - c.c;
    float u = dot(r, c.dir), w = dot(r, leftOf(c.dir));
    if (u > -c.uNeg - margin && u < c.uPos + margin && std::fabs(w) < ROAD_HALF + margin) return true;
  }
  return false;
}

inline void buildDeco(const Track& tr, SceneDeco& dc) {
  dc.trees.clear(); dc.bld.clear(); dc.trackSeed = tr.seed;
  Rng r(tr.seed * 31337u + 5u);
  for (float s = 0; s < tr.L; s += r.uni(6, 22)) {
    float side = r.uni() < 0.5f ? 1.f : -1.f;
    V2 P = tr.at(s, side * r.uni(8, 26));
    float ss, dd; tr.project(P, ss, dd);  // 他の区間の道路や横道に近すぎる木は置かない
    if (std::fabs(dd) < 7 || nearCrossRoad(tr, P, 4)) continue;
    dc.trees.push_back({P.x, r.uni(0.8f, 1.3f), P.z});
  }
  for (float s = 0; s < tr.L; s += r.uni(30, 70)) {
    float side = r.uni() < 0.5f ? 1.f : -1.f;
    V2 P = tr.at(s, side * r.uni(35, 70));
    float ss, dd; tr.project(P, ss, dd);
    if (std::fabs(dd) < 25 || nearCrossRoad(tr, P, 12)) continue;
    dc.bld.push_back({P.x, r.uni(6, 22), P.z});
  }
}

inline void drawCar(Raster& R, V2 c, float h, uint32_t color) {
  V2 f = {std::cos(h), std::sin(h)};
  Col body = hexc(color);
  R.box(c, f, CAR_LEN, CAR_WID, 0.28f, 1.0f, body);
  R.box(c - f * 0.3f, f, 2.2f, CAR_WID - 0.12f, 1.0f, 1.45f, mix(body, hexc(0x202830), 0.55f), 0.25f);
  V2 l = leftOf(f);
  for (float side : {-1.f, 1.f}) {  // テールランプ
    V2 p = c - f * (CAR_LEN * 0.5f + 0.02f) + l * (side * 0.6f);
    R.box(p, f, 0.06f, 0.35f, 0.7f, 0.9f, hexc(0xd01010));
  }
  for (float a : {-1.f, 1.f}) for (float side : {-1.f, 1.f}) {  // タイヤ
    V2 p = c + f * (a * 1.35f) + l * (side * (CAR_WID * 0.5f - 0.05f));
    R.box(p, f, 0.65f, 0.25f, 0.0f, 0.5f, hexc(0x141414));
  }
}

inline void drawPed(Raster& R, V2 c, V2 f, uint32_t color, float phase) {
  float sw = std::sin(phase) * 0.18f;
  V2 l = leftOf(f);
  R.box(c + l * 0.12f + f * sw, f, 0.22f, 0.2f, 0, 0.85f, hexc(0x2a3550));
  R.box(c - l * 0.12f - f * sw, f, 0.22f, 0.2f, 0, 0.85f, hexc(0x2a3550));
  R.box(c, f, 0.34f, 0.6f, 0.85f, 1.48f, hexc(color));
  R.box(c, f, 0.27f, 0.25f, 1.48f, 1.78f, hexc(0xe7c3a0));
}

inline V3 roadPt(const Track& tr, float s, float d, float y = 0) { V2 q = tr.at(s, d); return {q.x, y, q.z}; }
inline void roadQuad(Raster& R, const Track& tr, float s0, float s1, float d0, float d1, Col c, float zb) {
  R.quad(roadPt(tr, s0, d0), roadPt(tr, s0, d1), roadPt(tr, s1, d1), roadPt(tr, s1, d0), c, zb);
}

inline int gForceLight = -1;  // 実験用に信号の見た目だけを固定する（tools/light_probe.cpp）。-1 で本当の状態

// 本線の信号機。日本の横型で、運転席から見て左から青・黄・赤。
inline void drawSignal(Raster& R, const World& w, int k) {
  const Track& tr = w.track;
  const Crossing& c = tr.cross[k];
  V2 pos, tan, nor; tr.frame(c.sigS, pos, tan, nor);
  Col pole = hexc(0x8d949c);
  R.box(pos + nor * (ROAD_HALF + 1.2f), tan, 0.25f, 0.25f, 0, 5.3f, pole);
  R.box(pos + nor * (ROAD_HALF * 0.5f + 0.6f), nor, ROAD_HALF + 1.4f, 0.15f, 5.15f, 5.3f, pole);
  V2 hc = pos + nor * 1.0f;
  R.box(hc, tan, 0.45f, 2.1f, 4.35f, 5.05f, hexc(0x3a3f45));
  int l = gForceLight >= 0 ? gForceLight : (int)w.lightOf(k);  // gForceLight: 実験用（3 = 全部消灯）
  const uint32_t on[3] = {0x30ff90, 0xffd020, 0xff2a20}, off[3] = {0x16301f, 0x352e12, 0x3a1513};
  for (int i = 0; i < 3; i++) {
    V2 q = hc - tan * 0.24f + nor * (0.66f - 0.66f * i);
    bool lit = l == i;
    float r = lit ? 0.3f : 0.26f;
    V2 a = q + nor * r, b = q - nor * r;
    R.quad({a.x, 4.7f + r, a.z}, {b.x, 4.7f + r, b.z}, {b.x, 4.7f - r, b.z}, {a.x, 4.7f - r, a.z}, hexc(lit ? on[i] : off[i]), 1e-3f);
  }
}

inline void drawCrossRoad(Raster& R, const Crossing& c, V2 cp) {
  Col asphalt = hexc(0x55585c), white = hexc(0xeeeeee);
  V2 l = leftOf(c.dir);
  auto P = [&](float u, float v) { V2 q = c.c + c.dir * u + l * v; return V3{q.x, 0.f, q.z}; };
  for (float side : {-1.f, 1.f}) {
    float uMax = side > 0 ? c.uPos : c.uNeg;
    for (float u = ROAD_HALF; u < uMax; u += 4) {
      float u0 = side * u, u1 = side * std::min(uMax, u + 4);
      V2 m = c.c + c.dir * ((u0 + u1) * 0.5f);
      if (dot(m - cp, m - cp) > 230 * 230) continue;
      R.quad(P(u0, ROAD_HALF), P(u1, ROAD_HALF), P(u1, -ROAD_HALF), P(u0, -ROAD_HALF), asphalt);
      for (float e : {1.f, -1.f})
        R.quad(P(u0, e * (ROAD_HALF - 0.15f)), P(u1, e * (ROAD_HALF - 0.15f)), P(u1, e * (ROAD_HALF - 0.32f)), P(u0, e * (ROAD_HALF - 0.32f)), white, 2e-4f);
      if (u > ROAD_HALF + 4 && ((int)(u / 4) & 1))
        R.quad(P(u0, 0.1f), P(u1, 0.1f), P(u1, -0.1f), P(u0, -0.1f), white, 2e-4f);
    }
    // 横道の停止線（交差点へ向かう側の車線だけ）
    float us = side * (ROAD_HALF + 3.0f), us2 = side * (ROAD_HALF + 3.4f);
    float v0 = side < 0 ? 0.f : -ROAD_HALF, v1 = side < 0 ? ROAD_HALF : 0.f;
    R.quad(P(us, v0), P(us2, v0), P(us2, v1), P(us, v1), white, 3e-4f);
  }
}

// 世界全体を描く。drawEgo=false は車載カメラ（自分の車は写さない）
inline void drawWorld(Raster& R, const World& w, const SceneDeco& dc, bool drawEgo, uint32_t egoColor = 0xd23c32) {
  R.background();
  const Track& tr = w.track;
  V2 cp = {R.cam.pos.x, R.cam.pos.z};
  float camS, camD; tr.project(cp, camS, camD, (int)(w.ego.s / tr.ds));
  const float step = 2.0f;
  Col asphalt = hexc(0x55585c), asphalt2 = hexc(0x5d6064), white = hexc(0xeeeeee), red = hexc(0xc83232), shoulder = hexc(0x9a8f7a);
  float sBack = 20, sFwd = 220;  // 自車の前後だけを描く（周回コースの反対側は省略、遠景は霧）
  auto inBox = [&](float s0, float s1) {
    for (auto& c : tr.cross)
      if (c.type == INTERSECTION) { float a = tr.diff(s0, c.s), b = tr.diff(s1, c.s); if (b > -ROAD_HALF && a < ROAD_HALF) return true; }
    return false;
  };
  for (float a = -sBack; a < sFwd; a += step) {
    float s0 = camS + a, s1 = s0 + step;
    V2 c0, t0, n0, c1, t1, n1;
    tr.frame(s0, c0, t0, n0); tr.frame(s1, c1, t1, n1);
    auto P = [&](V2 c, V2 n, float d) { V2 q = c + n * d; return V3{q.x, 0.f, q.z}; };
    int seg = (int)std::floor(tr.wrap(s0) / step);
    Col as = (seg / 4) & 1 ? asphalt : asphalt2;
    if (inBox(s0, s1)) {  // 交差点の中: 路肩の代わりに横道のアスファルト
      R.quad(P(c0, n0, ROAD_HALF + 2.5f), P(c0, n0, -ROAD_HALF - 2.5f), P(c1, n1, -ROAD_HALF - 2.5f), P(c1, n1, ROAD_HALF + 2.5f), asphalt);
      continue;
    }
    R.quad(P(c0, n0, ROAD_HALF), P(c0, n0, -ROAD_HALF), P(c1, n1, -ROAD_HALF), P(c1, n1, ROAD_HALF), as);
    for (float side : {1.f, -1.f}) {
      Col sc = (seg & 1) ? red : white;
      R.quad(P(c0, n0, side * ROAD_HALF), P(c0, n0, side * (ROAD_HALF + 0.7f)), P(c1, n1, side * (ROAD_HALF + 0.7f)), P(c1, n1, side * ROAD_HALF), sc, 1e-4f);
      R.quad(P(c0, n0, side * (ROAD_HALF + 0.7f)), P(c0, n0, side * (ROAD_HALF + 2.5f)), P(c1, n1, side * (ROAD_HALF + 2.5f)), P(c1, n1, side * (ROAD_HALF + 0.7f)), shoulder, 1e-4f);
      float e0 = side * (ROAD_HALF - 0.15f), e1 = side * (ROAD_HALF - 0.32f);
      R.quad(P(c0, n0, e0), P(c0, n0, e1), P(c1, n1, e1), P(c1, n1, e0), white, 2e-4f);
    }
    bool nearX = false;  // 横断歩道の上には中央線を引かない
    for (auto& c : tr.cross) { float g = tr.diff(s0, c.cwA); if (g > -3 && g < (c.cwB - c.cwA) + 1) nearX = true; }
    if ((seg % 3) != 2 && !nearX)
      R.quad(P(c0, n0, 0.1f), P(c0, n0, -0.1f), P(c1, n1, -0.1f), P(c1, n1, 0.1f), white, 2e-4f);
  }
  // 横断歩道・停止線・交差点・信号
  for (int k = 0; k < (int)tr.cross.size(); k++) {
    const Crossing& c = tr.cross[k];
    if (c.type == INTERSECTION) drawCrossRoad(R, c, cp);
    float g = tr.diff(c.s, camS);
    if (g < -sBack - 10 || g > sFwd) continue;
    for (float d = -ROAD_HALF + 0.35f; d < ROAD_HALF - 0.3f; d += 0.9f) roadQuad(R, tr, c.cwA, c.cwB, d, d + 0.45f, white, 3e-4f);
    roadQuad(R, tr, c.stopS - 0.45f, c.stopS, -ROAD_HALF + 0.3f, ROAD_HALF - 0.3f, white, 3e-4f);
    if (c.type == INTERSECTION)  // 向こう側の横断歩道
      for (float d = -ROAD_HALF + 0.35f; d < ROAD_HALF - 0.3f; d += 0.9f) roadQuad(R, tr, c.s + 5, c.s + 9, d, d + 0.45f, white, 3e-4f);
    if (c.signal()) drawSignal(R, w, k);
  }
  // 木と建物
  Col trunk = hexc(0x6b4a2b), leaf = hexc(0x2f6e2a), leaf2 = hexc(0x3c7d33);
  V2 cf = {R.cam.F.x, R.cam.F.z};
  for (size_t i = 0; i < dc.trees.size(); i++) {
    const V3& t = dc.trees[i];
    V2 d = V2{t.x, t.z} - cp;
    if (dot(d, d) > 230 * 230 || dot(d, cf) < -6) continue;
    float k = t.y;
    R.box({t.x, t.z}, {1, 0}, 0.5f * k, 0.5f * k, 0, 2.0f * k, trunk);
    R.box({t.x, t.z}, {0.7071f, 0.7071f}, 3.2f * k, 3.2f * k, 1.6f * k, 6.0f * k, (i & 1) ? leaf : leaf2, 1.55f * k);
  }
  Col bcol[3] = {hexc(0xb8b2a6), hexc(0x9aa3ad), hexc(0xc9b79a)};
  for (size_t i = 0; i < dc.bld.size(); i++) {
    const V3& b = dc.bld[i];
    V2 d = V2{b.x, b.z} - cp;
    if (dot(d, d) > 250 * 250) continue;
    R.box({b.x, b.z}, {0.8f, 0.6f}, 14, 12, 0, b.y, bcol[i % 3]);
  }
  for (auto& c : w.npc) {
    V2 p = tr.at(c.s, c.d), d = p - cp;
    if (dot(d, d) > 220 * 220 || dot(d, cf) < -8) continue;
    drawCar(R, p, tr.headingAt(c.s), c.color);
  }
  for (auto& x : w.xcar) {
    if (!x.active) continue;
    V2 p = w.xcarPos(x), f = w.xcarFwd(x), d = p - cp;
    if (dot(d, d) > 220 * 220 || dot(d, cf) < -8) continue;
    drawCar(R, p, std::atan2(f.z, f.x), x.color);
  }
  for (auto& pd : w.ped) {
    V2 p = w.pedPos(pd), d = p - cp;
    if (dot(d, d) > 200 * 200 || dot(d, cf) < -4) continue;
    V2 pos, tan, nor; tr.frame(pd.s, pos, tan, nor);
    drawPed(R, p, nor * (float)pd.dir, pd.color, pd.crossing ? pd.d * 4.5f : 0);
  }
  if (drawEgo) drawCar(R, w.ego.pos(), w.ego.h, egoColor);
}

// ---------------------------------------------------------------- カメラ
constexpr int CAM_W = 128, CAM_H = 64;  // VLA に入る車載カメラの解像度

inline void onboardCamera(Camera& c, const Car& e) {
  V2 f = e.fwd();
  c.pos = {e.x + f.x * 0.6f, 1.35f, e.z + f.z * 0.6f};
  c.yaw = e.h; c.pitch = -0.10f; c.fovy = 50 * PI / 180; c.nearZ = 0.3f;
}
inline void chaseCamera(Camera& c, const Car& e, float& smoothYaw) {
  float dy = std::remainder(e.h - smoothYaw, 2 * PI);
  smoothYaw += dy * 0.12f;
  V2 f = {std::cos(smoothYaw), std::sin(smoothYaw)};
  c.pos = {e.x - f.x * 8.5f, 3.6f, e.z - f.z * 8.5f};
  c.yaw = smoothYaw; c.pitch = -0.20f; c.fovy = 55 * PI / 180; c.nearZ = 0.3f;
}

// 車載カメラ画像（CAM_H x CAM_W x RGB）。2 倍で描いて平均で縮める。
struct OnboardCam {
  Raster R;
  OnboardCam() { R.resize(CAM_W * 2, CAM_H * 2); }
  void capture(const World& w, const SceneDeco& dc, uint8_t* out) {
    onboardCamera(R.cam, w.ego);
    drawWorld(R, w, dc, false);
    for (int y = 0; y < CAM_H; y++)
      for (int x = 0; x < CAM_W; x++) {
        int acc[3] = {0, 0, 0};
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++) {
            uint32_t p = R.px[(y * 2 + dy) * R.W + x * 2 + dx];
            acc[0] += p & 255; acc[1] += (p >> 8) & 255; acc[2] += (p >> 16) & 255;
          }
        uint8_t* o = out + (y * CAM_W + x) * 3;
        o[0] = (uint8_t)((acc[0] + 2) / 4); o[1] = (uint8_t)((acc[1] + 2) / 4); o[2] = (uint8_t)((acc[2] + 2) / 4);
      }
  }
};

}  // namespace vd

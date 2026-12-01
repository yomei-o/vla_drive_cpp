// render.hpp — ソフトウェア 3D ラスタライザ（WebGL も OpenGL も使わない）。
// 三角形を透視投影して z バッファ付きで塗り、距離フォグをかける。空と芝生は行ごとに計算する。
#pragma once
#include "world.hpp"
#include <cstring>

namespace vd {

struct V3 { float x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 norm(V3 a) { float l = std::sqrt(dot(a, a)); return l > 0 ? a * (1 / l) : a; }

struct Col { float r, g, b; };
inline Col hexc(uint32_t c) { return {((c >> 16) & 255) / 255.f, ((c >> 8) & 255) / 255.f, (c & 255) / 255.f}; }
inline Col mix(Col a, Col b, float t) { return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; }

struct Camera {
  V3 pos{0, 0, 0};
  float yaw = 0, pitch = 0, fovy = 0.9f, nearZ = 0.25f, farZ = 260;
  V3 F, R, U;
  void setup() {
    F = {std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)};
    R = norm(V3{-std::sin(yaw), 0, std::cos(yaw)});
    U = cross(R, F);
  }
};

struct Light { Col sky0, sky1, fog, grass0, grass1; V3 sun; float fogFar; };
inline Light defaultLight() {
  return {hexc(0x6fa8e0), hexc(0xc9def0), hexc(0xc4d7e6), hexc(0x4f8a3c), hexc(0x5a9644), norm(V3{0.4f, 0.8f, 0.3f}), 230};
}

struct Raster {
  int W = 0, H = 0;
  std::vector<uint32_t> px;  // メモリ上は R,G,B,A の順（canvas の ImageData と同じ）
  std::vector<float> zb;     // 1/z（大きいほど手前）
  Camera cam;
  Light lt = defaultLight();
  float fpx = 1;

  void resize(int w, int h) { W = w; H = h; px.assign(w * h, 0); zb.assign(w * h, 0); }
  static uint32_t pack(Col c) {
    auto q = [](float v) { int i = (int)(v * 255.f + 0.5f); return (uint32_t)(i < 0 ? 0 : i > 255 ? 255 : i); };
    return q(c.r) | (q(c.g) << 8) | (q(c.b) << 16) | 0xff000000u;
  }
  float fogT(float dist) const { float t = dist / lt.fogFar; t = t * t; return t > 1 ? 1 : t; }

  // 空と芝生（地面 y=0 との交点を行ごとに一次式で求める）
  void background() {
    cam.setup();
    fpx = (H * 0.5f) / std::tan(cam.fovy * 0.5f);
    std::fill(zb.begin(), zb.end(), 0.f);
    for (int y = 0; y < H; y++) {
      float yc = H * 0.5f - y - 0.5f;
      V3 base = cam.U * yc + cam.F * fpx;  // x 方向の成分は cam.R * xc
      uint32_t* row = &px[y * W];
      if (base.y >= -1e-4f * fpx) {
        float e = std::min(1.f, std::max(0.f, base.y / fpx * 2.5f));
        uint32_t c = pack(mix(lt.sky1, lt.sky0, std::sqrt(e)));
        for (int x = 0; x < W; x++) row[x] = c;
        continue;
      }
      float t = cam.pos.y / -base.y;  // dir = base + R*xc のとき dir.y は xc によらない
      for (int x = 0; x < W; x++) {
        float xc = x + 0.5f - W * 0.5f;
        float gx = cam.pos.x + t * (base.x + cam.R.x * xc);
        float gz = cam.pos.z + t * (base.z + cam.R.z * xc);
        float dist = t * std::sqrt(base.x * base.x + base.z * base.z + base.y * base.y + xc * xc);
        int cx = (int)std::floor(gx * (1 / 6.0f)) + (int)std::floor(gz * (1 / 6.0f));
        Col g = (cx & 1) ? lt.grass0 : lt.grass1;
        row[x] = pack(mix(g, lt.fog, fogT(dist)));
      }
    }
  }

  struct PV { float x, y, iz; Col c; };  // 画面座標、1/z、色（フォグ込み）

  void rasterTri(const PV& a, const PV& b0, const PV& c0, bool zwrite = true) {
    PV b = b0, c = c0;
    float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (std::fabs(area) < 1e-8f) return;
    if (area < 0) { std::swap(b, c); area = -area; }
    int x0 = std::max(0, (int)std::floor(std::min({a.x, b.x, c.x})));
    int x1 = std::min(W - 1, (int)std::ceil(std::max({a.x, b.x, c.x})));
    int y0 = std::max(0, (int)std::floor(std::min({a.y, b.y, c.y})));
    int y1 = std::min(H - 1, (int)std::ceil(std::max({a.y, b.y, c.y})));
    if (x0 > x1 || y0 > y1) return;
    float inv = 1.0f / area;
    // エッジ関数 e_a: b->c, e_b: c->a, e_c: a->b
    auto E = [](const PV& p, const PV& q, float x, float y) { return (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x); };
    float dax = -(c.y - b.y), day = (c.x - b.x);
    float dbx = -(a.y - c.y), dby = (a.x - c.x);
    float dcx = -(b.y - a.y), dcy = (b.x - a.x);
    // 左上ルール相当: 共有辺の二重塗りを避けるため小さなバイアス
    float ba = (dax > 0 || (dax == 0 && day < 0)) ? 0 : -1e-5f;
    float bb = (dbx > 0 || (dbx == 0 && dby < 0)) ? 0 : -1e-5f;
    float bc = (dcx > 0 || (dcx == 0 && dcy < 0)) ? 0 : -1e-5f;
    for (int y = y0; y <= y1; y++) {
      float py = y + 0.5f, pxs = x0 + 0.5f;
      float ea = E(b, c, pxs, py), eb = E(c, a, pxs, py), ec = E(a, b, pxs, py);
      for (int x = x0; x <= x1; x++, ea += dax, eb += dbx, ec += dcx) {
        if (ea + ba < 0 || eb + bb < 0 || ec + bc < 0) continue;
        float wa = ea * inv, wb = eb * inv, wc = ec * inv;
        float iz = wa * a.iz + wb * b.iz + wc * c.iz;
        int o = y * W + x;
        if (iz <= zb[o]) continue;
        if (zwrite) zb[o] = iz;
        Col col = {wa * a.c.r + wb * b.c.r + wc * c.c.r, wa * a.c.g + wb * b.c.g + wc * c.c.g, wa * a.c.b + wb * b.c.b + wc * c.c.b};
        px[o] = pack(col);
      }
    }
  }

  // ワールド座標の三角形（色は面の明るさ込み）を描く。near 面でクリップする。
  void tri(V3 p0, V3 p1, V3 p2, Col base, float zbias = 0) {
    V3 P[3] = {p0, p1, p2};
    struct CV { float x, y, z, dist; };
    CV v[3];
    for (int i = 0; i < 3; i++) {
      V3 r = P[i] - cam.pos;
      v[i] = {dot(r, cam.R), dot(r, cam.U), dot(r, cam.F), std::sqrt(dot(r, r))};
    }
    if (v[0].z < cam.nearZ && v[1].z < cam.nearZ && v[2].z < cam.nearZ) return;
    if (v[0].dist > cam.farZ && v[1].dist > cam.farZ && v[2].dist > cam.farZ) return;
    // Sutherland–Hodgman（z = near）
    CV in[4], out[4]; int n = 0;
    for (int i = 0; i < 3; i++) {
      const CV &A = v[i], &B = v[(i + 1) % 3];
      bool ia = A.z >= cam.nearZ, ib = B.z >= cam.nearZ;
      if (ia) in[n++] = A;
      if (ia != ib) {
        float t = (cam.nearZ - A.z) / (B.z - A.z);
        in[n++] = {A.x + (B.x - A.x) * t, A.y + (B.y - A.y) * t, cam.nearZ, A.dist + (B.dist - A.dist) * t};
      }
    }
    (void)out;
    PV q[4];
    for (int i = 0; i < n; i++) {
      float iz = 1.0f / in[i].z;
      q[i] = {W * 0.5f + in[i].x * iz * fpx, H * 0.5f - in[i].y * iz * fpx, iz * (1 + zbias), mix(base, lt.fog, fogT(in[i].dist))};
    }
    for (int i = 1; i + 1 < n; i++) rasterTri(q[0], q[i], q[i + 1]);
  }
  void quad(V3 a, V3 b, V3 c, V3 d, Col col, float zbias = 0) { tri(a, b, c, col, zbias); tri(a, c, d, col, zbias); }
  Col shade(Col c, V3 nrm) const {
    float k = 0.55f + 0.45f * std::max(0.f, dot(norm(nrm), lt.sun));
    return {c.r * k, c.g * k, c.b * k};
  }
  // 向き付きの直方体。中心 (cx, cz)、前方 f、y は y0..y1
  void box(V2 c, V2 f, float len_, float wid, float y0, float y1, Col col, float shrinkTop = 0) {
    V2 l = leftOf(f);
    V2 hf = f * (len_ * 0.5f), hl = l * (wid * 0.5f);
    V2 tf = f * (len_ * 0.5f - shrinkTop), tl = l * (wid * 0.5f - shrinkTop * 0.3f);
    V2 b[4] = {c + hf + hl, c + hf - hl, c - hf - hl, c - hf + hl};
    V2 t[4] = {c + tf + tl, c + tf - tl, c - tf - tl, c - tf + tl};
    V3 B[4], T[4];
    for (int i = 0; i < 4; i++) { B[i] = {b[i].x, y0, b[i].z}; T[i] = {t[i].x, y1, t[i].z}; }
    V3 ctr = {c.x, (y0 + y1) * 0.5f, c.z};
    auto face = [&](V3 a, V3 bb, V3 cc, V3 d) {
      V3 nn = cross(bb - a, d - a);
      V3 mid = (a + cc) * 0.5f;
      if (dot(nn, mid - ctr) < 0) nn = nn * -1;
      if (dot(nn, cam.pos - mid) <= 0) return;  // 裏向きは描かない
      quad(a, bb, cc, d, shade(col, nn));
    };
    face(T[0], T[1], T[2], T[3]);
    for (int i = 0; i < 4; i++) { int j = (i + 1) % 4; face(B[i], B[j], T[j], T[i]); }
  }
};

}  // namespace vd

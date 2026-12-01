// web/main.cpp — ブラウザ版。描画はソフトウェア（RGBA バッファを JS が canvas の putImageData で貼るだけ）。
#include <emscripten/emscripten.h>
#include <cstdio>
#include <string>
#include <vector>
#include "policy.hpp"
#include "sigtext.hpp"
#include <chrono>
#include <fstream>
#include <sstream>

using namespace vd;

namespace {
World world;
SceneDeco deco;
Policy polNgram, polSig;  // 言葉の理解: 文字 n-gram 版 / SigLIP 2 版（目の部分は別々に学習した 2 つの方策）
Policy* policy = &polNgram;
SigText sig;
std::vector<int> needBuf;
Expert expert;
OnboardCam onboard;
Raster screen;
std::vector<uint8_t> camImg(CAM_W* CAM_H * 3);
std::vector<uint32_t> camRGBA(CAM_W* CAM_H);
std::string text = "左車線を走って";
int mode = 0;  // 0 = VLA, 1 = お手本, 2 = 手動
int view = 0;  // 0 = 追跡, 1 = 車載
int keys = 0;  // bit0 上, bit1 下, bit2 左, bit3 右
uint32_t trackSeed = 4242, sceneSeed = 1;
int nNpc = 8, nPed = 12;
float chaseYaw = 0, lastSteer = 0, lastV = 0, manualSteer = 0, manualV = 0;
float crashTimer = -1;
int crashes = 0, redRunsTotal = 0;
double dist = 0;
const float DT = 1.0f / 30;

int argmaxIntent() {
  auto p = policy->intentProbs(); int a = 0;
  for (int i = 1; i < N_INTENT; i++) if (p[i] > p[a]) a = i;
  return a;
}
void doReset() {
  redRunsTotal += world.redRuns;
  world.collided = world.offroad = false;
  world.reset(trackSeed, sceneSeed++, nNpc, 0, 8, nPed);
  if (deco.trackSeed != world.track.seed) buildDeco(world.track, deco);
  expert = Expert{};
  chaseYaw = world.ego.h; crashTimer = -1;
  manualSteer = 0; manualV = world.ego.v;
}
}  // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE int vd_init(int w, int h) {
  screen.resize(w, h);
  auto rd = [](const char* path) { std::ifstream f(path, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); };
  std::string a = rd("/policy.bin"), b = rd("/policy_siglip.bin");
  if (!polNgram.load(a.data(), a.size()) || !polSig.load(b.data(), b.size())) return 0;
  polNgram.setText(text);
  doReset();
  return 1;
}
EMSCRIPTEN_KEEPALIVE void vd_set_text(const char* t) { text = t; polNgram.setText(text); }
// ---- SigLIP 2（JS が /sig/ に tw0.bin, tw1.bin, tok.json, html5_entities.txt を置いてから呼ぶ）
EMSCRIPTEN_KEEPALIVE int vd_sig_load() {
  auto rd = [](const std::string& path) { std::ifstream f(path, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str(); };
  try {
    sig.load(rd("/sig/tw0.bin") + rd("/sig/tw1.bin"), rd("/sig/tok.json"), rd("/sig/html5_entities.txt"));
  } catch (...) { return 0; }
  return 1;
}
// この文に要る埋め込み表の塊: [個数, 番号...]
EMSCRIPTEN_KEEPALIVE int* vd_sig_needed(const char* t) {
  needBuf = sig.neededChunks(t);
  needBuf.insert(needBuf.begin(), (int)needBuf.size());
  return needBuf.data();
}
EMSCRIPTEN_KEEPALIVE void vd_sig_add_chunk(int c) {
  char nm[40]; std::snprintf(nm, sizeof nm, "/sig/emb/e%03d.bin", c);
  std::ifstream f(nm, std::ios::binary); std::stringstream ss; ss << f.rdbuf();
  sig.addChunk(c, ss.str());
  std::remove(nm);
}
// 文を SigLIP で 768 次元にして SigLIP 版の方策に渡す。かかった時間（ms）、失敗なら -1
EMSCRIPTEN_KEEPALIVE double vd_sig_set_text(const char* t) {
  auto t0 = std::chrono::steady_clock::now();
  auto v = sig.encode(t);
  if (v.empty()) return -1;
  polSig.setTextVec(v.data(), t);
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
// 0 = 文字 n-gram 版, 1 = SigLIP 2 版
EMSCRIPTEN_KEEPALIVE void vd_set_textmode(int m) { policy = m ? &polSig : &polNgram; }
EMSCRIPTEN_KEEPALIVE void vd_set_mode(int m) { mode = m; manualSteer = world.ego.steer; manualV = world.ego.v; }
EMSCRIPTEN_KEEPALIVE void vd_set_view(int v) { view = v; }
EMSCRIPTEN_KEEPALIVE void vd_set_keys(int k) { keys = k; }
EMSCRIPTEN_KEEPALIVE void vd_set_npc(int n) { nNpc = n; doReset(); }
EMSCRIPTEN_KEEPALIVE void vd_set_ped(int n) { nPed = n; doReset(); }
EMSCRIPTEN_KEEPALIVE void vd_new_track(int seed) { trackSeed = (uint32_t)seed; doReset(); }
EMSCRIPTEN_KEEPALIVE void vd_reset() { doReset(); }

// n ティック進めてから 1 枚描く
EMSCRIPTEN_KEEPALIVE void vd_step(int n) {
  for (int k = 0; k < n; k++) {
    if (crashTimer >= 0) {  // ぶつかったら少し止めてから置き直す
      crashTimer += DT;
      if (crashTimer > 1.5f) doReset();
      continue;
    }
    int it = argmaxIntent();
    float es, ev; expert.act(world, it, DT, es, ev);
    onboard.capture(world, deco, camImg.data());
    float s = es, v = ev;
    if (mode == 0) policy->act(camImg.data(), world.ego.v, s, v);
    else if (mode == 2) {
      float tgt = (keys & 4) ? 0.35f : (keys & 8) ? -0.35f : 0.f;
      manualSteer += std::clamp(tgt - manualSteer, -1.5f * DT, 1.5f * DT);
      if (keys & 1) manualV = std::min(25.f, manualV + 6 * DT);
      if (keys & 2) manualV = std::max(0.f, manualV - 10 * DT);
      s = manualSteer; v = manualV;
    }
    lastSteer = s; lastV = v;
    world.step(s, v, DT);
    dist += world.ego.v * DT;
    if (world.collided || world.offroad) { crashTimer = 0; crashes++; }
  }
  if (view == 0) chaseCamera(screen.cam, world.ego, chaseYaw);
  else { onboardCamera(screen.cam, world.ego); screen.cam.fovy = 55 * PI / 180; chaseYaw = world.ego.h; }
  drawWorld(screen, world, deco, view == 0);
  for (int i = 0; i < CAM_W * CAM_H; i++)
    camRGBA[i] = camImg[i * 3] | (camImg[i * 3 + 1] << 8) | (camImg[i * 3 + 2] << 16) | 0xff000000u;
}
EMSCRIPTEN_KEEPALIVE uint32_t* vd_fb() { return screen.px.data(); }
EMSCRIPTEN_KEEPALIVE uint32_t* vd_cam() { return camRGBA.data(); }
// 画面表示用の数値: [速度, 舵角, 目標速度, 横位置, 衝突の種類(1 車,2 横道の車,3 歩行者,9 コースアウト), 衝突回数, 走行距離, 時刻, 意図の確率 x5, 他車数, 信号無視]
EMSCRIPTEN_KEEPALIVE float* vd_info() {
  static float o[16];
  auto p = policy->intentProbs();
  o[0] = world.ego.v; o[1] = lastSteer; o[2] = lastV; o[3] = world.ego.d;
  o[4] = crashTimer >= 0 ? (world.collided ? (float)world.crashKind : 9.f) : 0.f; o[5] = (float)crashes; o[6] = (float)dist; o[7] = world.time;
  for (int i = 0; i < N_INTENT; i++) o[8 + i] = p[i];
  o[13] = (float)world.npc.size(); o[14] = (float)(redRunsTotal + world.redRuns);
  return o;
}
}

int main() { return 0; }

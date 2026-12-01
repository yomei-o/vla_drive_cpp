// vla_tool — 学習データづくり・評価・確認用のコマンドライン。ブラウザ版と同じヘッダを使う。
//   vla_tool render  trackSeed sceneSeed out.ppm [w h]       追跡視点と車載カメラの絵
//   vla_tool texts   out.tsv                                  指示文の一覧とトークン
//   vla_tool gen     out_prefix episodes seed0 [policy.bin p_policy]   データ生成（DAgger は policy を渡す）
//   vla_tool eval    policy.bin|expert episodes split [seed0] [temb.bin]  閉ループ評価（split: train|test|hard）
//   vla_tool infer   policy.bin prefix n [temb.bin]            データの先頭 n 件に推論（Python との一致確認用）
//   vla_tool textcls policy.bin [temb.bin]                     指示文 → 意図の分類だけを全文で確かめる
//   （temb.bin: SigLIP 版の方策用。texts.tsv の行の順に 768 次元。tools/sig_tool.cpp で作る）
//   vla_tool frames  policy.bin|expert trackSeed "指示文" nframes outdir [every]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "policy.hpp"
#include <algorithm>

using namespace vd;

static void writePPM(const char* path, const Raster& R) {
  FILE* f = std::fopen(path, "wb");
  std::fprintf(f, "P6\n%d %d\n255\n", R.W, R.H);
  for (uint32_t p : R.px) { unsigned char c[3] = {(unsigned char)(p & 255), (unsigned char)((p >> 8) & 255), (unsigned char)((p >> 16) & 255)}; std::fwrite(c, 1, 3, f); }
  std::fclose(f);
}
static bool readFile(const char* path, std::vector<char>& d) {
  FILE* f = std::fopen(path, "rb"); if (!f) return false;
  std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  d.resize(n); size_t r = std::fread(d.data(), 1, n, f); std::fclose(f); return r == (size_t)n;
}
static bool loadPolicy(Policy& P, const char* path) {
  std::vector<char> d;
  if (!readFile(path, d) || !P.load(d.data(), d.size())) { std::fprintf(stderr, "cannot load %s\n", path); return false; }
  return true;
}
static std::vector<float> gTemb;  // SigLIP の文ベクトル（texts.tsv の行の順。先頭は phrases() と同じ並び）
static bool loadTemb(const char* path) {
  std::vector<char> d; if (!readFile(path, d)) { std::fprintf(stderr, "cannot read %s\n", path); return false; }
  gTemb.resize(d.size() / 4); std::memcpy(gTemb.data(), d.data(), gTemb.size() * 4); return true;
}
// 方策に指示文を渡す（n-gram 版は文字列、SigLIP 版は前もって計算したベクトル）
static void applyText(Policy& P, int phraseIdx) {
  const char* t = phrases()[phraseIdx].text;
  if (P.sig) P.setTextVec(&gTemb[(size_t)phraseIdx * SIG_TXT_IN], t); else P.setText(t);
}
static int splitOf(const std::string& s) { return s == "train" ? 0 : s == "test" ? 1 : 2; }
static std::vector<int> phrasesOf(int intent, int test) {
  std::vector<int> v;
  const auto& P = phrases();
  for (int i = 0; i < (int)P.size(); i++) if (P[i].intent == intent && P[i].test == test) v.push_back(i);
  return v;
}

struct Ou { float x = 0; float step(Rng& r, float sigma, float theta, float dt) { x += -theta * x * dt + sigma * std::sqrt(dt) * r.normal(); return x; } };

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "see the header of tools/vla_tool.cpp\n"); return 1; }
  std::string cmd = argv[1];
  const float dt = 1.0f / 30;

  if (cmd == "render" && argc >= 5) {
    int W = argc > 6 ? std::atoi(argv[5]) : 640, H = argc > 6 ? std::atoi(argv[6]) : 360;
    World w; w.reset(std::atoi(argv[2]), std::atoi(argv[3]), 8, 0, 10, 16);
    SceneDeco dc; buildDeco(w.track, dc);
    int ck = argc > 7 ? std::atoi(argv[7]) : -1;  // 交差点 ck の手前に置く
    if (ck >= 0 && ck < (int)w.track.cross.size()) {
      float s0 = w.track.cross[ck].stopS - (argc > 8 ? std::atof(argv[8]) : 25);
      V2 P = w.track.at(s0, LANE_L); w.ego.x = P.x; w.ego.z = P.z; w.ego.h = w.track.headingAt(s0); w.egoHint = -1; w.updateEgoFrenet();
      w.time = argc > 9 ? std::atof(argv[9]) - w.track.cross[ck].offset + 2 * CYCLE : w.time;
    }
    Expert ex; for (int i = 0; i < 6; i++) { float s, v; ex.act(w, KEEP_LEFT, dt, s, v); w.step(s, v, dt); }
    for (auto& c : w.track.cross) std::printf("crossing type %d at s=%.0f\n", c.type, c.s);
    Raster R; R.resize(W, H);
    float sy = w.ego.h; chaseCamera(R.cam, w.ego, sy); drawWorld(R, w, dc, true);
    writePPM(argv[4], R);
    OnboardCam oc; std::vector<uint8_t> img(CAM_W * CAM_H * 3); oc.capture(w, dc, img.data());
    std::string p2 = std::string(argv[4]) + ".cam.ppm";
    FILE* f = std::fopen(p2.c_str(), "wb"); std::fprintf(f, "P6\n%d %d\n255\n", CAM_W, CAM_H); std::fwrite(img.data(), 1, img.size(), f); std::fclose(f);
    std::printf("track L=%.0f m, N=%d\n", w.track.L, w.track.N);
    return 0;
  }
  if (cmd == "texts" && argc >= 3) {
    // 先頭は phrases() と同じ並び（データの text 番号と対応）。その後ろに学習用の言い回しの飾り付き版。
    FILE* f = std::fopen(argv[2], "wb");
    auto row = [&](int intent, bool test, const std::string& t) {
      std::fprintf(f, "%d\t%d\t%s\t", intent, test ? 1 : 0, t.c_str());
      auto ids = tokenize(t);
      for (size_t i = 0; i < ids.size(); i++) std::fprintf(f, "%s%d", i ? " " : "", ids[i]);
      std::fprintf(f, "\n");
    };
    for (auto& p : phrases()) row(p.intent, p.test, p.text);
    int extra = 0;
    for (auto& p : phrases()) {
      if (p.test) continue;
      for (auto& v : affixed(p.text)) {
        bool clash = false;  // 評価用の文そのものになってしまうものは入れない
        for (auto& q : phrases()) if (q.test && v == q.text) clash = true;
        if (!clash) { row(p.intent, false, v); extra++; }
      }
    }
    std::fclose(f);
    std::printf("%zu phrases + %d affixed variants\n", phrases().size(), extra);
    return 0;
  }
  if (cmd == "gen" && argc >= 5) {
    std::string pre = argv[2];
    int eps = std::atoi(argv[3]); uint32_t seed0 = std::atoi(argv[4]);
    Policy P; bool usePol = argc >= 6 && loadPolicy(P, argv[5]);
    float pPol = argc >= 7 ? std::atof(argv[6]) : 0.7f;
    FILE* fi = std::fopen((pre + ".img").c_str(), "wb");
    FILE* fm = std::fopen((pre + ".meta").c_str(), "wb");
    OnboardCam oc; std::vector<uint8_t> img(CAM_W * CAM_H * 3);
    long total = 0, crashes = 0;
    for (int e = 0; e < eps; e++) {
      Rng r(seed0 * 1000003u + e);
      uint32_t tseed = r.irange(4000);  // 4000 以上のコースは評価用に取っておく
      auto pickIntent = [&]() { float u = r.uni(); return u < 0.2f ? KEEP_LEFT : u < 0.38f ? KEEP_RIGHT : u < 0.53f ? SLOW : u < 0.88f ? OVERTAKE : STOP; };
      int intent = pickIntent();
      int nNpc = r.irange(13);
      World w; w.reset(tseed, r.next(), nNpc, intent == KEEP_RIGHT ? 1 : (r.uni() < 0.2f ? 1 : 0), r.uni(0, 18), r.irange(18), r.uni() < 0.85f);
      SceneDeco dc; buildDeco(w.track, dc);
      Expert ex; Ou ou;
      auto pickText = [&](int it) { auto v = phrasesOf(it, false); return v[r.irange((int)v.size())]; };
      int text = pickText(intent);
      // この区間を誰が運転するか: 方策（DAgger）か、ノイズ入りのお手本か
      bool polDrive = usePol && r.uni() < pPol;
      float noiseSigma = r.uni(0.0f, 0.12f);
      float nextSwitch = w.time + r.uni(6, 20), stopT = 0;
      int steps = (int)(r.uni(30, 50) / dt);
      for (int k = 0; k < steps; k++) {
        if (w.time > nextSwitch || stopT > 3) {
          intent = pickIntent(); text = pickText(intent); nextSwitch = w.time + r.uni(6, 20); stopT = 0;
          polDrive = usePol && r.uni() < pPol;
        }
        float es, ev; ex.act(w, intent, dt, es, ev);
        float s = es, v = ev;
        bool sample = (k % 3) == 0;
        if (sample || polDrive) oc.capture(w, dc, img.data());
        if (polDrive) {
          P.setText(phrases()[text].text);
          P.act(img.data(), w.ego.v, s, v);
        } else {
          s += ou.step(r, noiseSigma, 1.5f, dt);
          v += r.uni(-1, 1);
        }
        if (sample) {
          float m[6] = {w.ego.v, es, ev, (float)intent, (float)text, s};
          std::fwrite(img.data(), 1, img.size(), fi); std::fwrite(m, 4, 6, fm); total++;
        }
        w.step(s, v, dt);
        if (intent == STOP && w.ego.v < 0.3f) stopT += dt;
        if (w.collided || w.offroad) { crashes++; break; }
      }
    }
    std::fclose(fi); std::fclose(fm);
    std::printf("%s: %ld samples, %d episodes, %ld ended by crash/offroad\n", pre.c_str(), total, eps, crashes);
    return 0;
  }
  if (cmd == "eval" && argc >= 5) {
    bool expert = std::string(argv[2]) == "expert";
    Policy P; if (!expert && !loadPolicy(P, argv[2])) return 1;
    int eps = std::atoi(argv[3]); int test = splitOf(argv[4]);
    uint32_t seed0 = argc >= 6 ? std::atoi(argv[5]) : 777;
    if (argc >= 7 && !loadTemb(argv[6])) return 1;
    if (P.sig && gTemb.empty()) { std::fprintf(stderr, "SigLIP policy needs temb.bin\n"); return 1; }
    OnboardCam oc; std::vector<uint8_t> img(CAM_W * CAM_H * 3);
    std::printf("%-16s %5s %6s %7s %8s %8s %8s %7s %6s\n", "intent", "eps", "crash", "offroad", "laneErr", "speed", "passed", "textOK", "redRun");
    long allRed = 0;
    for (int it = 0; it < N_INTENT; it++) {
      int crash = 0, off = 0, red = 0; double laneErr = 0, speed = 0; long nLane = 0, nSp = 0, passed = 0, textOK = 0;
      auto ph = phrasesOf(it, test);
      for (int e = 0; e < eps; e++) {
        Rng r(seed0 * 7777u + it * 1000 + e);
        World w; w.reset(4000 + r.irange(1000), r.next(), 4 + r.irange(9), it == KEEP_RIGHT ? 1 : 0, r.uni(5, 14), 12);
        SceneDeco dc; buildDeco(w.track, dc);
        Expert ex;
        if (!expert) {
          applyText(P, ph[e % ph.size()]);
          auto pr = P.intentProbs(); int am = 0; for (int i = 1; i < N_INTENT; i++) if (pr[i] > pr[am]) am = i;
          textOK += am == it;
        } else textOK++;
        std::vector<float> rel(w.npc.size());
        for (size_t i = 0; i < w.npc.size(); i++) rel[i] = w.track.diff(w.npc[i].s, w.ego.s);
        int steps = (int)(40 / dt);
        for (int k = 0; k < steps; k++) {
          float s, v; ex.act(w, it, dt, s, v);
          if (!expert) { oc.capture(w, dc, img.data()); P.act(img.data(), w.ego.v, s, v); }
          w.step(s, v, dt);
          if (k * dt > 5) {
            if (it != OVERTAKE) { laneErr += std::fabs(w.ego.d - (spec(it).lane ? LANE_R : LANE_L)); nLane++; }
            speed += w.ego.v; nSp++;
          }
          for (size_t i = 0; i < w.npc.size(); i++) {
            float d = w.track.diff(w.npc[i].s, w.ego.s);
            if (rel[i] > 0 && d <= 0 && d > -20) passed++;
            rel[i] = d;
          }
          if (w.collided || w.offroad) break;
        }
        if (w.collided) std::fprintf(stderr, "  crash kind %d t=%.1f v=%.1f d=%.2f\n", w.crashKind, w.time, w.ego.v, w.ego.d);
        crash += w.collided; off += w.offroad && !w.collided; red += w.redRuns;
      }
      std::printf("%-16s %5d %6d %7d %8.2f %8.2f %8.2f %7.2f %6d\n", intentName(it), eps, crash, off, nLane ? laneErr / nLane : 0.0,
                  nSp ? speed / nSp : 0.0, (double)passed / eps, (double)textOK / eps, red);
      allRed += red;
    }
    return 0;
  }
  if (cmd == "infer" && argc >= 5) {
    Policy P; if (!loadPolicy(P, argv[2])) return 1;
    std::string pre = argv[3]; int n = std::atoi(argv[4]);
    if (argc >= 6 && !loadTemb(argv[5])) return 1;
    FILE* fi = std::fopen((pre + ".img").c_str(), "rb"); FILE* fm = std::fopen((pre + ".meta").c_str(), "rb");
    std::vector<uint8_t> img(CAM_W * CAM_H * 3); float m[6];
    for (int i = 0; i < n; i++) {
      if (std::fread(img.data(), 1, img.size(), fi) != img.size() || std::fread(m, 4, 6, fm) != 6) break;
      applyText(P, (int)m[4]);
      float s, v; P.act(img.data(), m[0], s, v);
      std::printf("%.6f %.6f\n", s, v);
    }
    return 0;
  }
  if (cmd == "textcls" && argc >= 3) {
    Policy P; if (!loadPolicy(P, argv[2])) return 1;
    if (argc >= 4 && !loadTemb(argv[3])) return 1;
    int ok[3] = {0, 0, 0}, n[3] = {0, 0, 0};
    for (int i = 0; i < (int)phrases().size(); i++) {
      applyText(P, i);
      auto pr = P.intentProbs(); int am = 0; for (int k = 1; k < N_INTENT; k++) if (pr[k] > pr[am]) am = k;
      const Phrase& ph = phrases()[i];
      n[ph.test]++; ok[ph.test] += am == ph.intent;
      if (ph.test) std::printf("%s %s -> %s (%.2f)%s%s\n", ph.test == 1 ? "test" : "hard", ph.text, intentName(am), pr[am],
                               am == ph.intent ? "" : "   x 正解は ", am == ph.intent ? "" : intentName(ph.intent));
    }
    std::printf("train %d/%d  test %d/%d  hard %d/%d\n", ok[0], n[0], ok[1], n[1], ok[2], n[2]);
    return 0;
  }
  if (cmd == "frames" && argc >= 7) {
    bool expert = std::string(argv[2]) == "expert";
    Policy P; if (!expert && !loadPolicy(P, argv[2])) return 1;
    std::string text = argv[4]; int nf = std::atoi(argv[5]); std::string dir = argv[6];
    int every = argc >= 8 ? std::atoi(argv[7]) : 15;
    int intent = KEEP_LEFT;
    for (auto& p : phrases()) if (text == p.text) intent = p.intent;
    World w; w.reset(std::atoi(argv[3]), 5, 8, 0, 10, 14);
    SceneDeco dc; buildDeco(w.track, dc);
    Expert ex; OnboardCam oc; std::vector<uint8_t> img(CAM_W * CAM_H * 3);
    Raster R; R.resize(640, 360); float sy = w.ego.h;
    if (!expert) P.setText(text);
    for (int k = 0; k < nf * every; k++) {
      float s, v; ex.act(w, intent, dt, s, v);
      oc.capture(w, dc, img.data());
      if (!expert) P.act(img.data(), w.ego.v, s, v);
      w.step(s, v, dt);
      chaseCamera(R.cam, w.ego, sy);
      if (k % every == 0) {
        drawWorld(R, w, dc, true);
        for (int y = 0; y < CAM_H * 2; y++) for (int x = 0; x < CAM_W * 2; x++) {
          const uint8_t* q = &img[((y / 2) * CAM_W + x / 2) * 3];
          R.px[(y + 8) * R.W + x + 8] = q[0] | (q[1] << 8) | (q[2] << 16) | 0xff000000u;
        }
        char path[512]; std::snprintf(path, sizeof path, "%s/f%04d.ppm", dir.c_str(), k / every);
        writePPM(path, R);
      }
      if (w.collided || w.offroad) { std::printf("%s at t=%.1f\n", w.collided ? "crash" : "offroad", w.time); break; }
    }
    std::printf("t=%.1f v=%.1f d=%.2f\n", w.time, w.ego.v, w.ego.d);
    return 0;
  }
  std::fprintf(stderr, "bad command\n");
  return 1;
}

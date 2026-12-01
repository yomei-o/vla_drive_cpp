// light_probe — VLA が信号の色を見ているかを確かめる。
// 他車も歩行者もいない状態で、信号のある停止線の手前 dist m に 10 m/s で置き、信号だけを 青/黄/赤/消灯 に変えて
// VLA の目標速度を比べる。消灯は信号機の箱はあるが灯がどれも点いていない絵（色以外の手がかりだけ）。
//   light_probe policy.bin [temb.bin]
#include <cstdio>
#include <vector>
#include "policy.hpp"
using namespace vd;



int main(int argc, char** argv) {
  Policy P;
  {
    FILE* f = std::fopen(argv[1], "rb"); std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<char> d(n); std::fread(d.data(), 1, n, f); std::fclose(f);
    if (!P.load(d.data(), n)) return 1;
  }
  const char* text = "左車線を走って";
  if (P.sig) {
    FILE* f = std::fopen(argv[2], "rb"); std::vector<float> t(SIG_TXT_IN); std::fread(t.data(), 4, SIG_TXT_IN, f); std::fclose(f);
    P.setTextVec(t.data(), text);  // texts.tsv の 0 行目 = 「左車線を走って」
  } else P.setText(text);
  OnboardCam oc; std::vector<uint8_t> img(CAM_W * CAM_H * 3);
  const char* names[] = {"青", "黄", "赤", "消灯"};
  const float dists[] = {50, 40, 30, 20, 12, 6};
  std::printf("track  crossing  dist |   青    黄    赤   消灯   （VLA の目標速度 km/h、自車 36 km/h）\n");
  double sum[4][6] = {};
  int cnt = 0;
  for (uint32_t ts = 4000; ts < 4040 && cnt < 12; ts++) {
    World w; w.reset(ts, 1, 0, 0, 10, 0, false);
    SceneDeco dc; buildDeco(w.track, dc);
    for (int k = 0; k < (int)w.track.cross.size() && cnt < 12; k++) {
      const Crossing& c = w.track.cross[k];
      if (!c.signal()) continue;
      cnt++;
      for (int di = 0; di < 6; di++) {
        float s0 = c.stopS - dists[di] - HALF_LEN;
        V2 p = w.track.at(s0, LANE_L);
        w.ego = Car{}; w.ego.x = p.x; w.ego.z = p.z; w.ego.h = w.track.headingAt(s0); w.ego.v = 10;
        w.egoHint = -1; w.updateEgoFrenet();
        float v[4];
        for (int L = 0; L < 4; L++) {
          gForceLight = L;  // 0 青 1 黄 2 赤 3 消灯
          oc.capture(w, dc, img.data());
          float st; P.act(img.data(), w.ego.v, st, v[L]);
          sum[L][di] += v[L];
        }
        if (cnt <= 3) std::printf("%5u  %8d  %4.0f | %5.1f %5.1f %5.1f %5.1f\n", ts, k, dists[di], v[0] * 3.6, v[1] * 3.6, v[2] * 3.6, v[3] * 3.6);
      }
    }
  }
  std::printf("\n平均（信号 %d か所）\n dist |   青    黄    赤   消灯\n", cnt);
  for (int di = 0; di < 6; di++)
    std::printf(" %4.0f | %5.1f %5.1f %5.1f %5.1f\n", dists[di], sum[0][di] / cnt * 3.6, sum[1][di] / cnt * 3.6, sum[2][di] / cnt * 3.6, sum[3][di] / cnt * 3.6);
  (void)names;
  return 0;
}

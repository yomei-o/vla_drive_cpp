// sig_tool — SigLIP 2 の言葉側で texts.tsv の全行を 768 次元にする（学習・評価用）。
//   sig_tool docs/siglip model/html5_entities.txt model/texts.tsv out_temb.bin [shard nshards]   分けるときは行 i % nshards == shard だけ
//   sig_tool docs/siglip model/html5_entities.txt - "文" ...      文ごとに先頭の値と時間を表示
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include "sigtext.hpp"

static std::string readAll(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(1); }
  std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "see tools/sig_tool.cpp\n"); return 1; }
  std::string dir = argv[1];
  vd::SigText st;
  st.load(readAll(dir + "/tw0.bin") + readAll(dir + "/tw1.bin"), readAll(dir + "/tok.json"), readAll(argv[2]));
  std::vector<std::string> texts;
  bool tsv = std::string(argv[3]) != "-";
  if (tsv) {
    std::ifstream f(argv[3], std::ios::binary); std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      size_t a = line.find('\t'), b = line.find('\t', a + 1), c = line.find('\t', b + 1);
      texts.push_back(line.substr(b + 1, c - b - 1));
    }
  } else for (int i = 4; i < argc; i++) texts.push_back(argv[i]);
  std::vector<float> all;
  auto t0 = std::chrono::steady_clock::now();
  int shard = argc >= 7 && tsv ? std::atoi(argv[5]) : 0, nsh = argc >= 7 && tsv ? std::atoi(argv[6]) : 1;
  for (size_t i = 0; i < texts.size(); i++) {
    if ((int)(i % nsh) != shard) continue;
    for (int c : st.neededChunks(texts[i])) {
      char nm[32]; std::snprintf(nm, sizeof nm, "/emb/e%03d.bin", c);
      st.addChunk(c, readAll(dir + nm));
    }
    auto t1 = std::chrono::steady_clock::now();
    auto v = st.encode(texts[i]);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    all.insert(all.end(), v.begin(), v.end());
    if (!tsv) std::printf("%s: %.4f %.4f %.4f ... (%.0f ms)\n", texts[i].c_str(), v[0], v[1], v[2], ms);
    else if (i % 50 == 0) std::fprintf(stderr, "%zu/%zu\n", i, texts.size());
  }
  if (tsv) {
    FILE* f = std::fopen(argv[4], "wb"); std::fwrite(all.data(), 4, all.size(), f); std::fclose(f);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%zu texts -> %s (%.1f s)\n", texts.size(), argv[4], s);
  }
  return 0;
}

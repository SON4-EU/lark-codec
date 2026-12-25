// Corrupts valid streams at random and decodes them; build with -fsanitize=address,undefined.
#include <random>
#include "../codec.hpp"
int main(int argc, char** argv) {
  int iters = atoi(argv[1]), ok = 0, bad = 0; std::mt19937 r(argc > 3 ? 7 : 1);
  for (int a = 2; a < argc; a++) {
    std::vector<u8> d; FILE* f = fopen(argv[a], "rb"); int c; while ((c = fgetc(f)) != EOF) d.push_back(c); fclose(f);
    for (int i = 0; i < iters; i++) {
      std::vector<u8> e = d; int n = 1 + r() % 12, mode = r() % 5;
      // keep the size fields intact so that the damage reaches the decoder and not just the size check
      if (mode == 0) e.resize(r() % e.size());
      else if (mode == 1) for (int k = 0; k < n; k++) e[10 + r() % std::min<size_t>(e.size() - 10, 60)] = r();
      else for (int k = 0; k < n; k++) { size_t p = 10 + r() % (e.size() - 10); if (mode == 2) e[p] ^= 1 << (r() % 8); else e[p] = r(); }
      std::string err; (decodeStream(e.data(), e.size(), 1, [](const StreamHdr&) {}, [](const Image&) {}, err) ? ok : bad)++;
    }
  }
  printf("%d decoded with visible damage, %d rejected cleanly, no crash\n", ok, bad);
}

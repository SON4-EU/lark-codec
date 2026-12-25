#include <chrono>
#include <thread>
#include "codec.hpp"
static int usage() {
  fputs("Lark video codec\n"
        "  lark enc [options] in.y4m out.lark    ('-' = stdin/stdout)\n"
        "  lark dec [-t threads] in.lark out.y4m\n"
        "encoder options:\n"
        "  -q N        quality, 1 (best) to 51 (smallest), default 28\n"
        "  -s N        speed: 0 slow, 1 normal, 2 fast; default 1\n"
        "  -t N        threads, default: all cores\n"
        "  -k N        largest distance between key frames, default 250\n"
        "  -v          per-picture log\n", stderr);
  return 2;
}
static bool readLine(FILE* f, std::string& s) { s.clear(); int c; while ((c = fgetc(f)) != EOF && c != '\n') { s += (char)c; if (s.size() > 1000) return false; } return c == '\n'; }
int main(int argc, char** argv) {
  if (argc < 2) return usage();
  std::string mode = argv[1]; EncCfg cfg; cfg.threads = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::string> pos;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-v") cfg.verbose = true;
    else if (a.size() == 2 && a[0] == '-' && strchr("qstk", a[1])) {
      if (++i >= argc) return usage();
      char* e; double v = strtod(argv[i], &e); if (*e || e == argv[i]) { fprintf(stderr, "bad value for %s: %s\n", a.c_str(), argv[i]); return 2; }
      if (a[1] == 'q') cfg.qp = clip3(1, 51, (int)v); else if (a[1] == 's') cfg.speed = clip3(0, 2, (int)v); else if (a[1] == 't') cfg.threads = clip3(1, 64, (int)v);
      else cfg.keyint = clip3(1, 1 << 30, (int)v);
    } else if (a.size() > 1 && a[0] == '-') return usage();
    else pos.push_back(a);
  }
  if (pos.size() != 2) return usage();
  FILE* in = pos[0] == "-" ? stdin : fopen(pos[0].c_str(), "rb");
  if (!in) { fprintf(stderr, "cannot open %s\n", pos[0].c_str()); return 1; }
  FILE* out = pos[1] == "-" ? stdout : fopen(pos[1].c_str(), "wb");
  if (!out) { fprintf(stderr, "cannot write %s\n", pos[1].c_str()); return 1; }
  auto t0 = std::chrono::steady_clock::now(); bool wok = true;
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  if (mode == "enc") {
    std::string l; StreamHdr sh; sh.w = 0;
    if (!readLine(in, l) || l.compare(0, 9, "YUV4MPEG2")) { fputs("input must be y4m (use: ffmpeg -i video.mp4 -pix_fmt yuv420p -f yuv4mpegpipe -)\n", stderr); return 1; }
    for (size_t p = l.find(' '); p != std::string::npos; p = l.find(' ', p + 1)) {
      const char* s = l.c_str() + p + 1;
      if (*s == 'W') sh.w = atoi(s + 1); else if (*s == 'H') sh.h = atoi(s + 1);
      else if (*s == 'F') { if (sscanf(s + 1, "%d:%d", &sh.fpsN, &sh.fpsD) != 2) { sh.fpsN = 25; sh.fpsD = 1; } }
      else if (*s == 'C' && strncmp(s, "C420", 4)) { fputs("only 8-bit 4:2:0 is supported (add -pix_fmt yuv420p)\n", stderr); return 1; }
      else if (*s == 'C' && !strncmp(s, "C420p1", 6)) { fputs("only 8-bit 4:2:0 is supported (add -pix_fmt yuv420p)\n", stderr); return 1; }
    }
    if (sh.w < 1 || sh.h < 1 || sh.w > 16384 || sh.h > 16384) { fputs("bad picture size\n", stderr); return 1; }
    size_t bytes = 0; bool cut = false;
    int n = encodeStream(sh, cfg, [&]() -> ImageP {
      std::string h; if (!readLine(in, h) || h.compare(0, 5, "FRAME")) return nullptr;
      ImageP im = std::make_shared<Image>(); im->init(sh.w, sh.h);
      if (fread(im->d.data(), 1, im->d.size(), in) != im->d.size()) { cut = true; return nullptr; }
      return im;
    }, [&](const u8* d, size_t k) { bytes += k; if (fwrite(d, 1, k, out) != k) wok = false; });
    if (cut) fputs("warning: input ended inside a picture; that picture was dropped\n", stderr);
    double t = secs();
    fprintf(stderr, "%d frames, %zu bytes, %.1f kbit/s, %.2f s, %.1f fps\n", n, bytes, n ? bytes * 8.0 * sh.fpsN / sh.fpsD / n / 1000 : 0.0, t, n / t);
  } else if (mode == "dec") {
    std::vector<u8> d; u8 b[65536]; size_t k; while ((k = fread(b, 1, sizeof b, in)) > 0) d.insert(d.end(), b, b + k);
    std::string err; int n = 0;
    bool ok = decodeStream(d.data(), d.size(), cfg.threads, [&](const StreamHdr& s) { fprintf(out, "YUV4MPEG2 W%d H%d F%d:%d Ip A1:1 C420jpeg\n", s.w, s.h, s.fpsN, s.fpsD); },
      [&](const Image& im) { n++; if (fputs("FRAME\n", out) < 0 || fwrite(im.d.data(), 1, im.d.size(), out) != im.d.size()) wok = false; }, err);
    double t = secs(); fprintf(stderr, "%d frames, %.2f s, %.1f fps\n", n, t, n / t);
    if (!ok) { fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
  } else return usage();
  if (fflush(out) || !wok) { fputs("write error\n", stderr); return 1; }
  return 0;
}

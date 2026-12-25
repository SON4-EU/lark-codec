// Public interface of the Lark codec.
#pragma once
#include <functional>
#include <string>
#include "common.hpp"

struct Image {  // 8-bit 4:2:0 picture, tightly packed Y, U, V
  int w = 0, h = 0;
  std::vector<u8> d;
  void init(int W, int H) { w = W; h = H; d.resize((size_t)W * H + 2 * (size_t)((W + 1) / 2) * ((H + 1) / 2)); }
};
struct StreamHdr { int w = 0, h = 0, fpsN = 25, fpsD = 1; };
struct EncCfg {
  int qp = 28, threads = 1, speed = 1, keyint = 250;
  bool verbose = false;
};
typedef std::shared_ptr<Image> ImageP;

// Pulls pictures from `read` (null = end), pushes stream bytes to `write`. Returns number of pictures.
int encodeStream(const StreamHdr& sh, const EncCfg& cfg, std::function<ImageP()> read, std::function<void(const u8*, size_t)> write);
// Pushes decoded pictures in display order. Returns false on a damaged or unsupported stream.
bool decodeStream(const u8* data, size_t n, int threads, std::function<void(const StreamHdr&)> onHeader,
                  std::function<void(const Image&)> onFrame, std::string& err);

// ---- shared by encoder and decoder drivers
void packHdr(std::vector<u8>& o, const FrameHdr& h);
bool unpackHdr(const u8*& p, const u8* e, FrameHdr& h);

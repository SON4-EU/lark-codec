// Browser build of the decoder. JavaScript copies a stream into alloc(n) and calls decode(p, n);
// every picture arrives through the imported function env.picture(ptr, w, h).
#include "../codec.hpp"
extern "C" {
__attribute__((import_module("env"), import_name("picture"))) void picture(const u8*, int, int);
__attribute__((export_name("alloc"))) u8* alloc(int n) { return (u8*)malloc(n); }
__attribute__((export_name("release"))) void release(u8* p) { free(p); }
__attribute__((export_name("decode"))) int decode(const u8* p, int n) {
  std::string e;
  return decodeStream(p, n, 1, [](const StreamHdr&) {}, [](const Image& i) { picture(i.d.data(), i.w, i.h); }, e);
}
}

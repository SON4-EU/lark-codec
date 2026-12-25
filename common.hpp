// Lark video codec - shared core: everything the encoder and decoder must agree on.
// All reconstruction is integer-only, so decoding is bit-exact on every machine.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int16_t i16;
typedef int8_t i8;

#define INL inline __attribute__((always_inline))
static INL int clip3(int lo, int hi, int v) { return v < lo ? lo : v > hi ? hi : v; }
static INL u8 clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (u8)v; }
static INL int ilog2(u32 v) { return 31 - __builtin_clz(v); }

enum { CTU = 64, PAD = 96, MAXREF = 4, NSLOT = 12, NMERGE = 6, NCTXSLOT = 8 };

// ---------------------------------------------------------------- data types
struct Mv {
  i16 x = 0, y = 0;
  bool operator==(const Mv& o) const { return x == o.x && y == o.y; }
};
struct Motion {
  Mv mv[2];
  i8 ref[2] = {-1, -1};
  bool operator==(const Motion& o) const {
    for (int l = 0; l < 2; l++) {
      if (ref[l] != o.ref[l]) return false;
      if (ref[l] >= 0 && !(mv[l] == o.mv[l])) return false;
    }
    return true;
  }
};
// One coding unit. A copy is stored in every 8x8 cell the unit covers.
struct CU {
  Motion m;
  Mv mvd[2];
  i16 x = 0, y = 0;
  u8 lw = 3, lh = 3;
  u8 intra = 0, skip = 0, merge = 0, mergeIdx = 0;
  u8 tuSplit = 0, cmode = 0;
  u8 mode[4] = {1, 1, 1, 1};
  u8 tx[4] = {0, 0, 0, 0};
  u8 cbf = 0;  // bits 0-3 luma TUs, 4 cb, 5 cr
  u8 mvp[2] = {0, 0};
  u8 qp = 0;
};

struct Plane {
  int w = 0, h = 0, st = 0;
  std::vector<u8> buf;
  u8* p = nullptr;
  void init(int W, int H) {
    w = W; h = H; st = (W + 2 * PAD + 63) & ~63;
    buf.assign((size_t)st * (H + 2 * PAD) + 64, 128);
    p = buf.data() + (size_t)PAD * st + PAD;
  }
  void extend() {
    for (int y = 0; y < h; y++) {
      memset(p + y * st - PAD, p[y * st], PAD);
      memset(p + y * st + w, p[y * st + w - 1], st - PAD - w);
    }
    for (int y = 1; y <= PAD; y++) {
      memcpy(p - y * st - PAD, p - PAD, st);
      memcpy(p + (h - 1 + y) * st - PAD, p + (h - 1) * st - PAD, st);
    }
  }
};

struct Frame {
  int w = 0, h = 0, cw = 0, ch = 0;  // coded size (multiple of 8), size in 8x8 cells
  Plane pl[3];
  std::vector<CU> cu;
  int poc = 0;
  bool isI = true;
  int nref[2] = {0, 0};
  int refPoc[2][MAXREF] = {};
  std::vector<u8> sub[16];  // encoder only: quarter-pel planes
  void init(int W, int H) {
    w = W; h = H; cw = W >> 3; ch = H >> 3;
    pl[0].init(W, H); pl[1].init(W / 2, H / 2); pl[2].init(W / 2, H / 2);
    cu.assign(cw * ch, CU());
  }
  CU& at(int x, int y) { return cu[(y >> 3) * cw + (x >> 3)]; }
  void fill(const CU& u) {
    int n = 1 << (u.lw - 3);
    for (int y = 0; y < 1 << (u.lh - 3); y++) {
      CU* r = &cu[((u.y >> 3) + y) * cw + (u.x >> 3)];
      for (int x = 0; x < n; x++) r[x] = u;
    }
  }
};
typedef std::shared_ptr<Frame> FrameP;

struct FrameHdr {
  int poc = 0, layer = 0, isI = 0, qp = 30, qgLog = 4, tq = 1;
  int nref[2] = {0, 0};
  int refSlot[2][MAXREF] = {};
  int storeSlot = 255;               // 255: not kept as a reference
  int ctxLoad = 255, ctxSave = 255;  // 255: none
};

// ---------------------------------------------------------------- probability models
struct Ctx { u16 a = 32768, b = 32768; u8 n = 0; };
struct Mix { int w[3] = {26000, 26000, 26000}; };

static const u8 kRateA[8] = {1, 2, 2, 3, 3, 4, 4, 5};
static const u8 kRateB[32] = {1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5,
                              5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7};
static INL int ctxP(const Ctx& c) { return (c.a + c.b) >> 1; }
static INL void ctxUp(Ctx& c, int v) {
  int ra = kRateA[c.n < 7 ? c.n : 7], rb = kRateB[c.n];
  if (v) { c.a += (65535 - c.a) >> ra; c.b += (65535 - c.b) >> rb; }
  else { c.a -= c.a >> ra; c.b -= c.b >> rb; }
  if (c.n < 31) c.n++;
}

struct Tables {
  i16 stretch[4096];
  u16 squash[4096];
  u32 cost[513];  // bits * 1024 for probability i/512
  Tables() {
    for (int i = 0; i < 4096; i++) {
      double p = (i + 0.5) / 4096;
      stretch[i] = (i16)lround(std::log(p / (1 - p)) * 256);
      double q = 65536.0 / (1 + std::exp(-(i - 2048) / 256.0));
      squash[i] = (u16)clip3(64, 65472, (int)lround(q));
    }
    for (int i = 0; i <= 512; i++) cost[i] = (u32)lround(-std::log2(std::max(i, 1) / 512.0 * 0.998 + 0.001) * 1024);
  }
};
extern const Tables T;

static INL u32 binCost(const Ctx& c, int v) { int p = ctxP(c); return T.cost[(v ? p : 65536 - p) >> 7]; }

static INL int mixP(const Mix& m, const int* s) {
  int64_t d = (int64_t)m.w[0] * s[0] + (int64_t)m.w[1] * s[1] + (int64_t)m.w[2] * s[2];
  return T.squash[clip3(0, 4095, (int)(d >> 16) + 2048)];
}
static INL void mixUp(Mix& m, const int* s, int p, int v) {
  int e = ((v << 16) - p) >> 4;
  for (int i = 0; i < 3; i++) m.w[i] = clip3(-(1 << 19), 1 << 19, m.w[i] + ((s[i] * e * 2 + 32768) >> 16));
}

// ---------------------------------------------------------------- arithmetic coder
struct Enc {
  std::vector<u8> out;
  uint64_t low = 0; u32 range = 0xFFFFFFFFu; u8 cache = 0; uint64_t csz = 1;
  void shift() {
    if ((u32)low < 0xFF000000u || (low >> 32)) {
      u8 c = cache;
      do { out.push_back((u8)(c + (u8)(low >> 32))); c = 0xFF; } while (--csz);
      cache = (u8)((u32)low >> 24);
    }
    csz++;
    low = (u32)(low << 8);
  }
  INL void put(int v, int p16) {
    u32 b = (range >> 15) * (u32)(p16 >> 1);
    if (v) range = b; else { low += b; range -= b; }
    while (range < (1u << 24)) { range <<= 8; shift(); }
  }
  INL int bin(int v, Ctx& c) { put(v, clip3(64, 65472, ctxP(c))); ctxUp(c, v); return v; }
  INL int bin3(int v, Ctx& a, Ctx& b, Ctx& c, Mix& m) {
    int s[3] = {T.stretch[ctxP(a) >> 4], T.stretch[ctxP(b) >> 4], T.stretch[ctxP(c) >> 4]};
    int p = mixP(m, s);
    put(v, p); mixUp(m, s, p, v); ctxUp(a, v); ctxUp(b, v); ctxUp(c, v);
    return v;
  }
  INL int raw(int v) {
    range >>= 1; if (v) low += range;
    while (range < (1u << 24)) { range <<= 8; shift(); }
    return v;
  }
  int bits(int v, int n) { for (int i = n - 1; i >= 0; i--) raw((v >> i) & 1); return v; }
  void flush() {
    for (int i = 0; i < 5; i++) shift();
    while (!out.empty() && out.back() == 0) out.pop_back();  // decoder reads zeros past the end
  }
  enum { decoding = 0 };
};
struct Dec {
  const u8 *p, *e; u32 range = 0xFFFFFFFFu, code = 0;
  Dec(const u8* d, size_t n) : p(d), e(d + n) { next(); for (int i = 0; i < 4; i++) code = code << 8 | next(); }
  INL u8 next() { return p < e ? *p++ : 0; }
  INL int get(int p16) {
    u32 b = (range >> 15) * (u32)(p16 >> 1); int v;
    if (code < b) { range = b; v = 1; } else { code -= b; range -= b; v = 0; }
    while (range < (1u << 24)) { range <<= 8; code = code << 8 | next(); }
    return v;
  }
  INL int bin(int, Ctx& c) { int v = get(clip3(64, 65472, ctxP(c))); ctxUp(c, v); return v; }
  INL int bin3(int, Ctx& a, Ctx& b, Ctx& c, Mix& m) {
    int s[3] = {T.stretch[ctxP(a) >> 4], T.stretch[ctxP(b) >> 4], T.stretch[ctxP(c) >> 4]};
    int p = mixP(m, s), v = get(p);
    mixUp(m, s, p, v); ctxUp(a, v); ctxUp(b, v); ctxUp(c, v);
    return v;
  }
  INL int raw(int) {
    range >>= 1; int v = code >= range; if (v) code -= range;
    while (range < (1u << 24)) { range <<= 8; code = code << 8 | next(); }
    return v;
  }
  int bits(int, int n) { int v = 0; while (n--) v = v << 1 | raw(0); return v; }
  enum { decoding = 1 };
};
// Rate estimator: same interface, counts bits (x1024), never changes the models.
struct Est {
  u32 n = 0;
  INL int bin(int v, Ctx& c) { n += binCost(c, v); return v; }
  INL int bin3(int v, Ctx& a, Ctx&, Ctx&, Mix&) { n += binCost(a, v); return v; }
  INL int raw(int v) { n += 1024; return v; }
  int bits(int v, int k) { n += 1024 * k; return v; }
  enum { decoding = 0 };
};
// Exp-Golomb with raw bits (rare escapes)
template <class C> int codeEG(C& c, int v, int k) {
  int n = 0;
  if (C::decoding) {
    while (n < 20 && c.raw(0)) n++;
    int base = ((1 << n) - 1) << k;
    return base + c.bits(0, n + k);
  }
  while (n < 20 && v >= ((1 << (n + 1)) - 1) << k) n++;
  for (int i = 0; i < n; i++) c.raw(1);
  if (n < 20) c.raw(0);
  c.bits(v - (((1 << n) - 1) << k), n + k);
  return v;
}

struct Ctxs {
  Ctx part[4][3][3], skip[3], intra[3], merge[2], mergeIdx[NMERGE], dir[4][2], ref[2][3], mvp;
  Ctx mvdC[2][16], mvdM[2][16];
  Ctx nxn, mpm, mpmIdx[2], rem[32], cm[5], rootCbf, tuSplit[4], cbfY[2][3], cbfC[2][3], tx[2][5][3];
  Ctx dqp[4];
  Ctx last[2][2][4][10], cg[2][3];
  Ctx sigA[3][2][3][8], sigB[2][7][8][3], sigC[2][3][3][6];
  Ctx gtA[2][2][3][7], gtB[2][2][7][4], gtC[2][2][3][8];
  Ctx esc[4][10];
  Mix sigM[2][3], gtM[2][2];  // keep the mixers last
  Ctxs() {}
  explicit Ctxs(bool intra);     // trained starting point
};

// ---------------------------------------------------------------- transforms
struct Tx {
  // [type][log2-2][freq][pos]: 0 = DCT-2, 1 = DST-7, 2 = DCT-8
  i16 m[3][4][32][32];
  float f[3][4][32][32], ft[3][4][32][32];
  u16 scan[4][4][1024];  // x | y << 8
  Tx();
};
extern const Tx X;
static INL int txV(int t) { return t == 0 ? 0 : t <= 2 ? 1 : 2; }
static INL int txH(int t) { return t == 0 ? 0 : (t & 1) ? 1 : 2; }

extern const int kDeq[6];
static inline int chromaQp(int qp) {
  static const u8 t[22] = {30, 31, 32, 33, 33, 34, 35, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  return qp < 30 ? qp : t[std::min(qp - 30, 21)];
}
// dequantise + inverse transform + add to prediction already in dst
void addResidual(u8* dst, int st, const i16* lev, int ls, int lw, int lh, int tx, int qp);

// ---------------------------------------------------------------- prediction
void predIntra(Frame& f, const CU& u, int pl, int x, int y, int lw, int lh, int mode, u8* dst, int ds);
void predLM(Frame& f, const CU& u, int pl, u8* dst, int ds);
void predInter(Frame* const refs[2][MAXREF], const Motion& m, int x, int y, int w, int h, u8* dy, int sy, u8* du, u8* dv, int sc);
void mcLuma(const Plane& r, int x, int y, int w, int h, Mv mv, i16* d, int ds);

struct FrameCtx {  // per-frame state shared by syntax + candidate derivation
  Frame* f = nullptr;
  Frame* refs[2][MAXREF] = {};
  bool sameLists = false;
};
int buildMerge(const FrameCtx& fc, int x, int y, int w, int h, Motion* out);
void buildMvp(const FrameCtx& fc, int x, int y, int w, int h, int list, int ref, Mv out[2]);
void deblock(Frame& f);
extern const u8 kZ[8][8];
static INL bool availZ(const Frame& f, int cx, int cy, int nx, int ny) {  // is (nx,ny) coded before the CU at (cx,cy)?
  if (nx < 0 || ny < 0 || nx >= f.w || ny >= f.h) return false;
  int a = (ny >> 6) * 4096 + (nx >> 6), b = (cy >> 6) * 4096 + (cx >> 6);
  if (a != b) return a < b;
  return kZ[(ny >> 3) & 7][(nx >> 3) & 7] < kZ[(cy >> 3) & 7][(cx >> 3) & 7];
}

template <class F> INL void forTU(const CU& u, F fn) {
  if (u.lw == 6 || u.lh == 6) {
    int i = 0, tw = std::min<int>(u.lw, 5), th = std::min<int>(u.lh, 5);
    for (int y = 0; y < 1 << u.lh; y += 1 << th)
      for (int x = 0; x < 1 << u.lw; x += 1 << tw) fn(i++, u.x + x, u.y + y, tw, th);
  } else if (u.tuSplit) {
    int w = 1 << (u.lw - 1), h = 1 << (u.lh - 1);
    for (int i = 0; i < 4; i++) fn(i, u.x + (i & 1) * w, u.y + (i >> 1) * h, u.lw - 1, u.lh - 1);
  } else fn(0, u.x, u.y, u.lw, u.lh);
}
static INL bool canSplitTU(const CU& u) { return u.lw <= 5 && u.lh <= 5; }

// ---------------------------------------------------------------- coefficient contexts
// Trellis-coded quantisation: states 0,1 reconstruct at even multiples of the step, states 2,3 at odd ones (and zero).
// The parity of each coded level picks the next state. Stored levels are the multiples themselves.
static const u8 kNext[4][2] = {{0, 2}, {2, 0}, {1, 3}, {3, 1}};
static const u8 kSigSet[4] = {0, 0, 1, 2};
struct CoefCtx { int db, s, sA, dq, near2, wide; };
static const u8 kDq[64] = {0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                           7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
static const u8 kSb[16] = {0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6};
enum { AS = 36 };  // stride of the padded magnitude array
static INL CoefCtx coefCtx(const u8* A, int x, int y) {
  const u8* a = A + y * AS + x;
  CoefCtx k;
  int r = a[1], r2 = a[2], d = a[AS], d2 = a[2 * AS], g = a[AS + 1];
  k.s = r + r2 + d + d2 + g;
  int q = x + y;
  k.db = q < 2 ? 0 : q < 5 ? 1 : 2;
  k.sA = std::min(k.s, 7);
  k.dq = kDq[q];
  k.near2 = std::min(r + d, 2);
  int wd = k.s + a[3] + a[3 * AS] + a[AS + 2] + a[2 * AS + 1];
  k.wide = wd < 4 ? wd : wd < 7 ? 4 : 5;
  return k;
}
static INL int riceK(int s) { return s < 9 ? 0 : s < 20 ? 1 : s < 45 ? 2 : 3; }
static const u8 kLastG[32] = {0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9};
static const u8 kLastMin[10] = {0, 1, 2, 3, 4, 6, 8, 12, 16, 24};

template <class C> INL int codeLastPart(C& c, Ctx* t, int v, int l) {
  int mx = kLastG[(1 << l) - 1], g = C::decoding ? 0 : kLastG[v];
  int i = 0;
  while (i < mx && c.bin(i < g, t[i])) i++;
  if (i < 4) return i;
  int nb = (i >> 1) - 1;
  return kLastMin[i] + c.bits(C::decoding ? 0 : v - kLastMin[i], nb);
}

// Coefficients of one transform block. cls: 0 intra, 1 inter, 2 non-DCT
template <class C> void codeCoefs(C& c, Ctxs& t, i16* lev, int st, int lw, int lh, int pl, int cls, bool tq) {
  const u16* sc = X.scan[lw - 2][lh - 2];
  int pc = pl > 0, szc = lw + lh - 4, w = 1 << lw, h = 1 << lh;
  int last = -1, lx = 0, ly = 0, total = w * h;
  if (!C::decoding) {
    for (int i = total - 1; i >= 0; i--)
      if (lev[(sc[i] >> 8) * st + (sc[i] & 255)]) { last = i; break; }
    lx = sc[last] & 255; ly = sc[last] >> 8;
  }
  lx = codeLastPart(c, t.last[pc][0][lw - 2], lx, lw);
  ly = codeLastPart(c, t.last[pc][1][lh - 2], ly, lh);
  if (C::decoding) {
    int want = lx | ly << 8;
    // the 4x4 group order is a diagonal scan; find the group then the position
    for (int g = 0; g < total; g += 16)
      if (((sc[g] & 0xfcfc) == (want & 0xfcfc))) { for (int i = g; i < g + 16; i++) if (sc[i] == want) last = i; break; }
  }
  u8 A[AS * AS];
  memset(A, 0, AS * (h + 3));
  u8 cgf[9][9] = {};
  int ngt = 0, qs = 0;
  for (int g = last >> 4; g >= 0; g--) {
    int gx = (sc[g << 4] & 255) >> 2, gy = (sc[g << 4] >> 8) >> 2;
    int nb = cgf[gy][gx + 1] + cgf[gy + 1][gx];
    int hi = std::min(last, (g << 4) + 15);
    bool coded = false;
    if (g != last >> 4 && g > 0) {
      int any = 0;
      if (!C::decoding) for (int i = g << 4; i <= hi; i++) any |= lev[(sc[i] >> 8) * st + (sc[i] & 255)];
      coded = true;
      if (!c.bin(any != 0, t.cg[pc][nb])) continue;
    }
    cgf[gy][gx] = 1;
    bool seen = false;
    for (int i = hi; i >= g << 4; i--) {
      int x = sc[i] & 255, y = sc[i] >> 8;
      i16& L = lev[y * st + x];
      CoefCtx k = coefCtx(A, x, y);
      int a = C::decoding ? 0 : (std::abs(L) + (qs >> 1)) >> 1;
      int sig = 1;
      if (i != last && !(coded && !seen && (i & 15) == 0))
        sig = c.bin3(a > 0, t.sigA[kSigSet[qs]][pc][k.db][k.sA], t.sigB[pc][szc][k.dq][k.near2], t.sigC[pc][cls][nb][k.wide], t.sigM[pc][k.db]);
      if (!sig) { if (tq) qs = kNext[qs][0]; continue; }
      seen = true;
      int sb = kSb[std::min(k.s, 15)], v = 1;
      for (int j = 0; j < 2; j++) {
        int hdr = std::min(ngt, 3);
        if (!c.bin3(a > v, t.gtA[j][pc][k.db][sb], t.gtB[j][pc][szc][hdr], t.gtC[j][pc][cls][k.dq], t.gtM[j][pc])) break;
        v++;
      }
      if (v == 3) {
        int kk = riceK(k.s), e = a - 3, q = 0, mx = 10;
        if (C::decoding) {
          while (q < mx && c.bin(0, t.esc[kk][q])) q++;
          e = q < mx ? (q << kk) + c.bits(0, kk) : (mx << kk) + codeEG(c, 0, kk + 1);
          e = std::min(e, 16000);
        } else {
          int pq = std::min(e >> kk, mx);
          while (q < mx && c.bin(q < pq, t.esc[kk][q])) q++;
          if (q < mx) c.bits(e & ((1 << kk) - 1), kk); else codeEG(c, e - (mx << kk), kk + 1);
        }
        v = 3 + e;
      }
      if (v > 1) ngt++;
      A[y * AS + x] = (u8)std::min(v, 60);
      int s = c.raw(L < 0);
      if (C::decoding) { int r = 2 * v - (qs >> 1); L = (i16)(s ? -r : r); }
      if (tq) qs = kNext[qs][v & 1];
    }
  }
}

// ---------------------------------------------------------------- block syntax
static INL int modeAt(const Frame& f, int x, int y) {
  const CU& n = f.cu[(y >> 3) * f.cw + (x >> 3)];
  return n.intra ? n.mode[((y >> 2) & 1) * 2 + ((x >> 2) & 1)] : 1;
}
void mpmList(int a, int b, int out[3]);

struct QpState { int last = 30; bool pending = false; };

template <class C> struct Syn {
  C& c; Ctxs& t; FrameCtx& fc; QpState& q; int qgLog = 4; bool tq = true;
  Syn(C& c_, Ctxs& t_, FrameCtx& f_, QpState& q_, int qg = 4, bool tq_ = true) : c(c_), t(t_), fc(f_), q(q_), qgLog(qg), tq(tq_) {}

  // 0 none, 1 quad, 2 horizontal halves, 3 vertical halves
  int partition(int x, int y, int ls, int v) {
    Frame& f = *fc.f;
    int s = 1 << ls;
    bool cx = x + s > f.w, cy = y + s > f.h;
    if (ls == 3) return 0;
    int k = 0;
    if (y > 0) k += f.at(x, y - 1).lw < ls;
    if (x > 0) k += f.at(x - 1, y).lh < ls;
    Ctx* p = t.part[ls - 3][k];
    if (cx || cy) {
      if (cy && !cx && y + s / 2 == f.h) return c.bin(v == 2, p[1]) ? 2 : 1;
      if (cx && !cy && x + s / 2 == f.w) return c.bin(v == 3, p[1]) ? 3 : 1;
      return 1;
    }
    if (!c.bin(v != 0, p[0])) return 0;
    if (!c.bin(v >= 2, p[1])) return 1;
    return c.bin(v == 3, p[2]) ? 3 : 2;
  }
  int mvdComp(int v, int k) {
    int a = std::abs(v), n = a ? ilog2(a) + 1 : 0, i = 0;
    while (i < 15 && c.bin(i < n, t.mvdC[k][i])) i++;
    if (!i) return 0;
    if (C::decoding) a = 1;
    if (i > 1) {
      int hb = c.bin((a >> (i - 2)) & 1, t.mvdM[k][i]);
      int lo = i > 2 ? c.bits(a & ((1 << (i - 2)) - 1), i - 2) : 0;
      a = (1 << (i - 1)) | hb << (i - 2) | lo;
    }
    return c.raw(v < 0) ? -a : a;
  }
  void lumaMode(CU& u, int i) {
    int px = u.x + (i & 1) * 4, py = u.y + (i >> 1) * 4;
    int a = 1, b = 1, m[3];
    if (i & 1) a = u.mode[i - 1]; else if (px > 0) a = modeAt(*fc.f, px - 1, py);
    if (i & 2) b = u.mode[i - 2]; else if (py > 0 && (py & 63)) b = modeAt(*fc.f, px, py - 1);
    mpmList(a, b, m);
    int v = u.mode[i], hit = v == m[0] ? 0 : v == m[1] ? 1 : v == m[2] ? 2 : -1;
    if (c.bin(hit >= 0, t.mpm)) {
      int k = c.bin(hit > 0, t.mpmIdx[0]) ? 1 + c.bin(hit > 1, t.mpmIdx[1]) : 0;
      u.mode[i] = m[k];
      return;
    }
    if (m[0] > m[1]) std::swap(m[0], m[1]);
    if (m[1] > m[2]) std::swap(m[1], m[2]);
    if (m[0] > m[1]) std::swap(m[0], m[1]);
    int r = v; for (int k = 2; k >= 0; k--) r -= v > m[k];
    int node = 1; for (int k = 4; k >= 0; k--) node = node * 2 + c.bin((r >> k) & 1, t.rem[node]);
    r = node - 32;
    for (int k = 0; k < 3; k++) r += r >= m[k];
    u.mode[i] = r;
  }
  void pred(CU& u) {
    Frame& f = *fc.f;
    const CU* L = u.x > 0 ? &f.at(u.x - 1, u.y) : nullptr;
    const CU* A = u.y > 0 ? &f.at(u.x, u.y - 1) : nullptr;
    int w = 1 << u.lw, h = 1 << u.lh;
    if (!f.isI) {
      u.skip = c.bin(u.skip, t.skip[(L && L->skip) + (A && A->skip)]);
      if (u.skip) u.intra = 0, u.merge = 1;
      else {
        u.intra = c.bin(u.intra, t.intra[(L && L->intra) + (A && A->intra)]);
        if (!u.intra) u.merge = c.bin(u.merge, t.merge[u.lw + u.lh > 8]);
      }
      if (!u.intra) {
        if (u.merge) {
          int i = 0;
          while (i < NMERGE - 1 && c.bin(i < u.mergeIdx, t.mergeIdx[i])) i++;
          u.mergeIdx = i;
          if (C::decoding) { Motion m[NMERGE]; buildMerge(fc, u.x, u.y, w, h, m); u.m = m[i]; }
        } else {
          int sz = std::min(u.lw + u.lh - 6, 6) >> 1;
          int d = u.m.ref[0] >= 0 ? (u.m.ref[1] >= 0 ? 2 : 0) : 1;
          d = c.bin(d == 2, t.dir[sz][0]) ? 2 : (fc.sameLists ? 0 : c.bin(d == 1, t.dir[sz][1]));
          for (int l = 0; l < 2; l++) {
            if (d != 2 && d != l) { u.m.ref[l] = -1; u.m.mv[l] = Mv(); continue; }
            int r = 0, n = f.nref[l] - 1;
            while (r < n && c.bin(r < u.m.ref[l], t.ref[l][std::min(r, 2)])) r++;
            u.m.ref[l] = r;
            u.mvd[l].x = mvdComp(u.mvd[l].x, 0);
            u.mvd[l].y = mvdComp(u.mvd[l].y, 1);
            u.mvp[l] = c.bin(u.mvp[l], t.mvp);
            if (C::decoding) {
              Mv p[2]; buildMvp(fc, u.x, u.y, w, h, l, r, p);
              u.m.mv[l].x = p[u.mvp[l]].x + u.mvd[l].x; u.m.mv[l].y = p[u.mvp[l]].y + u.mvd[l].y;
            }
          }
        }
        return;
      }
    } else u.intra = 1, u.skip = 0;
    if (canSplitTU(u)) u.tuSplit = c.bin(u.tuSplit, u.lw + u.lh == 6 ? t.nxn : t.tuSplit[std::min((u.lw + u.lh - 6) >> 1, 1)]);
    bool nxn = u.tuSplit && u.lw == 3 && u.lh == 3;
    for (int i = 0; i < (nxn ? 4 : 1); i++) lumaMode(u, i);
    if (!nxn) u.mode[1] = u.mode[2] = u.mode[3] = u.mode[0];
    int i = 0; while (i < 5 && c.bin(i < u.cmode, t.cm[i])) i++;
    u.cmode = i;
  }
  void codeTxType(int& v, int in, int sz) {
    Ctx* k = t.tx[in][sz];
    if (!c.bin(v > 0, k[0])) { v = 0; return; }
    if (c.bin(v == 1, k[1])) { v = 1; return; }
    if (c.bin(v == 2, k[2])) { v = 2; return; }
    v = 3 + c.raw(v == 4);
  }
  // cy/cb/cr: coefficient planes of the CTU, strides 64/32/32
  void resi(CU& u, i16* cy, i16* cb, i16* cr) {
    if (u.skip) { u.cbf = 0; u.qp = q.last; return; }
    if (!u.intra && !c.bin(u.cbf != 0, t.rootCbf)) { u.cbf = 0; u.qp = q.last; return; }
    int in = !u.intra;
    if (in && canSplitTU(u)) u.tuSplit = c.bin(u.tuSplit, t.tuSplit[2 + (u.lw + u.lh > 8)]);
    int cb1 = c.bin((u.cbf >> 4) & 1, t.cbfC[0][in]);
    int cr1 = c.bin((u.cbf >> 5) & 1, t.cbfC[1][cb1]);
    int nc = cb1 << 4 | cr1 << 5;
    bool one = !(u.lw == 6 || u.lh == 6 || u.tuSplit);
    int cyb = 0;
    if (in && !nc && one) cyb = 1;  // root flag already says something is coded
    else forTU(u, [&](int i, int, int, int, int) { cyb |= c.bin((u.cbf >> i) & 1, t.cbfY[in][one ? 0 : 1 + (cyb > 0)]) << i; });
    u.cbf = nc | cyb;
    if (u.cbf && q.pending) {
      int d = u.qp - q.last, a = std::abs(d), i = 0;
      while (i < 30 && c.bin(i < a, t.dqp[std::min(i, 3)])) i++;
      if (i && c.raw(d < 0)) i = -i;
      q.last = clip3(0, 51, q.last + i); q.pending = false;
    }
    u.qp = q.last;
    int ox = u.x & 63, oy = u.y & 63;
    forTU(u, [&](int i, int x, int y, int lw, int lh) {
      if (!((u.cbf >> i) & 1)) { u.tx[i] = 0; return; }
      int tt = u.tx[i];
      if (lw <= 4 && lh <= 4) codeTxType(tt, in, lw + lh - 4); else tt = 0;
      u.tx[i] = tt;
      codeCoefs(c, t, cy + (y & 63) * 64 + (x & 63), 64, lw, lh, 0, tt ? 2 : in, tq);
    });
    if (cb1) codeCoefs(c, t, cb + oy / 2 * 32 + ox / 2, 32, u.lw - 1, u.lh - 1, 1, in, tq);
    if (cr1) codeCoefs(c, t, cr + oy / 2 * 32 + ox / 2, 32, u.lw - 1, u.lh - 1, 2, in, tq);
  }
};
static INL int chromaMode(const CU& u) {  // 0 = LM, 1 = same as luma, then planar, DC, V, H
  static const u8 m[6] = {255, 0, 0, 1, 26, 10};
  return u.cmode == 1 ? u.mode[0] : m[u.cmode];
}
// Build the final pixels of a CU into the frame from its levels (used by the decoder and by the encoder's final step).
void reconCU(FrameCtx& fc, const CU& u, const i16* cy, const i16* cb, const i16* cr);

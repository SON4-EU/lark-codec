#include <cstddef>
#include "common.hpp"

const Tables T;
const Tx X;
const int kDeq[6] = {161, 181, 203, 228, 256, 287};  // round(4 * 64 * 2^((qp-4)/6))

const u8 kZ[8][8] = {{0, 1, 4, 5, 16, 17, 20, 21},     {2, 3, 6, 7, 18, 19, 22, 23},     {8, 9, 12, 13, 24, 25, 28, 29},
                     {10, 11, 14, 15, 26, 27, 30, 31}, {32, 33, 36, 37, 48, 49, 52, 53}, {34, 35, 38, 39, 50, 51, 54, 55},
                     {40, 41, 44, 45, 56, 57, 60, 61}, {42, 43, 46, 47, 58, 59, 62, 63}};

Tx::Tx() {
  const double pi = 3.14159265358979323846;
  memset(m, 0, sizeof m); memset(f, 0, sizeof f); memset(ft, 0, sizeof ft);
  for (int l = 0; l < 4; l++) {
    int N = 4 << l;
    for (int k = 0; k < N; k++)
      for (int n = 0; n < N; n++) {
        double b[3];
        b[0] = (k ? std::sqrt(2.0 / N) : std::sqrt(1.0 / N)) * std::cos(pi * (2 * n + 1) * k / (2.0 * N));
        b[1] = std::sqrt(4.0 / (2 * N + 1)) * std::sin(pi * (2 * k + 1) * (n + 1) / (2 * N + 1));
        b[2] = std::sqrt(4.0 / (2 * N + 1)) * std::cos(pi * (2 * k + 1) * (2 * n + 1) / (4 * N + 2));
        for (int t = 0; t < 3; t++) {
          m[t][l][k][n] = (i16)lround(b[t] * 4096);
          f[t][l][k][n] = (float)b[t];
          ft[t][l][n][k] = (float)b[t];
        }
      }
  }
  for (int a = 0; a < 4; a++)
    for (int b = 0; b < 4; b++) {
      int gw = 1 << a, gh = 1 << b, n = 0;
      for (int d = 0; d < gw + gh - 1; d++)
        for (int gy = std::min(d, gh - 1); gy >= 0 && d - gy < gw; gy--) {
          int gx = d - gy;
          for (int e = 0; e < 7; e++)
            for (int y = std::min(e, 3); y >= 0 && e - y < 4; y--)
              scan[a][b][n++] = (gx * 4 + e - y) | (gy * 4 + y) << 8;
        }
    }
}

void addResidual(u8* __restrict dst, int st, const i16* lev, int ls, int lw, int lh, int tx, int qp) {
  int w = 1 << lw, h = 1 << lh, kx = 0, ky = 0;
  alignas(32) i16 d[32][32], tmp[32][32];
  int mul = kDeq[(qp + 1) % 6] * (1 << ((qp + 1) / 6));  // half of the nominal step: levels count half steps
  for (int y = 0; y < h; y++) {
    int any = 0;
    for (int x = 0; x < w; x++) any |= lev[y * ls + x];
    if (!any) continue;
    for (; ky < y; ky++) memset(d[ky], 0, sizeof d[0]);
    ky = y + 1;
    for (int x = 0; x < w; x++) {
      int v = lev[y * ls + x];
      if (v) kx = std::max(kx, x + 1);
      int64_t q = ((int64_t)v * mul + 64) >> 7;
      d[y][x] = (i16)(q < -32768 ? -32768 : q > 32767 ? 32767 : q);
    }
  }
  if (!ky) return;
  kx = std::min(w, (kx + 7) & ~7);
  const auto& mv = X.m[txV(tx)][lh - 2];
  const auto& mh = X.m[txH(tx)][lw - 2];
  for (int y = 0; y < h; y++) {
    alignas(32) int acc[32];
    for (int x = 0; x < kx; x++) acc[x] = 512;
    for (int k = 0; k < ky; k++) {
      int c = mv[k][y];
      const i16* s = d[k];
      for (int x = 0; x < kx; x++) acc[x] += s[x] * c;
    }
    for (int x = 0; x < kx; x++) tmp[y][x] = (i16)clip3(-32768, 32767, acc[x] >> 10);
  }
  for (int y = 0; y < h; y++) {
    alignas(32) int acc[32];
    for (int x = 0; x < w; x++) acc[x] = 32768;
    for (int l = 0; l < kx; l++) {
      int c = tmp[y][l];
      if (!c) continue;
      const i16* s = mh[l];
      for (int x = 0; x < w; x++) acc[x] += s[x] * c;
    }
    u8* o = dst + y * st;
    for (int x = 0; x < w; x++) o[x] = clip8(o[x] + (acc[x] >> 16));
  }
}

// ---------------------------------------------------------------- intra
void mpmList(int a, int b, int o[3]) {
  if (a == b) {
    if (a < 2) { o[0] = 0; o[1] = 1; o[2] = 26; }
    else { o[0] = a; o[1] = 2 + ((a + 29) & 31); o[2] = 2 + ((a - 2 + 1) & 31); }
  } else {
    o[0] = a; o[1] = b;
    o[2] = (a != 0 && b != 0) ? 0 : (a != 1 && b != 1) ? 1 : 26;
  }
}

// Is the luma position (nx,ny) already reconstructed when predicting the TU at (tx,ty) in CU u?
static bool availPx(const Frame& f, const CU& u, int tx, int ty, int th, int nx, int ny) {
  if (nx < 0 || ny < 0 || nx >= f.w || ny >= f.h) return false;
  int x1 = u.x + (1 << u.lw), y1 = u.y + (1 << u.lh);
  if (nx >= u.x && nx < x1 && ny >= u.y && ny < y1) return ny < ty || (nx < tx && ny < ty + th);
  if (nx >= u.x && nx < x1) return ny < u.y;
  if (ny >= u.y && ny < y1) return nx < u.x;
  return availZ(f, u.x, u.y, nx, ny);
}

void predIntra(Frame& f, const CU& u, int pl, int x, int y, int lw, int lh, int mode, u8* dst, int ds) {
  int w = 1 << lw, h = 1 << lh, L = w + h, sh = pl ? 1 : 0;
  const u8* s = f.pl[pl].p + y * f.pl[pl].st + x;
  int st = f.pl[pl].st;
  // border[0..L-1] = left column bottom to top, border[L] = corner, border[L+1..2L] = top row left to right
  u8 bufA[2 * 64 + 1 + 32], bufB[2 * 64 + 1 + 32];
  u8* b = bufA + 8;
  int unit = pl ? 2 : 4;
  bool any = false;
  int firstV = -1;
  u8 av[2 * 64 + 1];
  int ty = y << sh, tx = x << sh;
  for (int i = 0; i < L; i += unit) {
    bool a = availPx(f, u, tx, ty, h << sh, tx - 1, (y + i) << sh);
    for (int j = i; j < i + unit; j++) { av[L - 1 - j] = a; if (a) b[L - 1 - j] = s[j * st - 1]; }
    a = availPx(f, u, tx, ty, h << sh, (x + i) << sh, ty - 1);
    for (int j = i; j < i + unit; j++) { av[L + 1 + j] = a; if (a) b[L + 1 + j] = s[j - st]; }
  }
  av[L] = availPx(f, u, tx, ty, h << sh, tx - 1, ty - 1);
  if (av[L]) b[L] = s[-st - 1];
  for (int i = 0; i <= 2 * L && firstV < 0; i++) if (av[i]) firstV = i, any = true;
  if (!any) { memset(b, 128, 2 * L + 1); }
  else {
    for (int i = 0; i < firstV; i++) b[i] = b[firstV];
    for (int i = firstV + 1; i <= 2 * L; i++) if (!av[i]) b[i] = b[i - 1];
  }
  int sz = (lw + lh) >> 1;
  if (pl == 0 && mode != 1) {
    static const int thr[6] = {99, 99, 99, 7, 1, 0};
    int md = std::min(std::abs(mode - 26), std::abs(mode - 10));
    if (mode == 0 ? sz >= 3 : md > thr[sz]) {
      u8* o = bufB + 8;
      o[0] = b[0]; o[2 * L] = b[2 * L];
      for (int i = 1; i < 2 * L; i++) o[i] = (b[i - 1] + 2 * b[i] + b[i + 1] + 2) >> 2;
      b = o;
    }
  }
  const u8* top = b + L + 1;                 // top[i]
  auto left = [&](int i) { return (int)b[L - 1 - i]; };
  int scale = (lw + lh - 2) >> 2;
  if (mode == 0) {
    int tr = top[w], bl = left(h);
    for (int r = 0; r < h; r++) {
      int l = left(r), wT = 32 >> std::min(31, (r << 1) >> scale);
      for (int c = 0; c < w; c++) {
        int v = (((w - 1 - c) * l + (c + 1) * tr) * h + ((h - 1 - r) * top[c] + (r + 1) * bl) * w + w * h) >> (lw + lh + 1);
        int wL = 32 >> std::min(31, (c << 1) >> scale);
        dst[r * ds + c] = (wL * l + wT * top[c] + (64 - wL - wT) * v + 32) >> 6;
      }
    }
  } else if (mode == 1) {
    int sum = 0, n = 0;
    if (w >= h) { for (int i = 0; i < w; i++) sum += top[i]; n += w; }
    if (h >= w) { for (int i = 0; i < h; i++) sum += left(i); n += h; }
    int v = (sum + n / 2) / n;
    for (int r = 0; r < h; r++) {
      int wT = 32 >> std::min(31, (r << 1) >> scale);
      for (int c = 0; c < w; c++) {
        int wL = 32 >> std::min(31, (c << 1) >> scale);
        dst[r * ds + c] = (wL * left(r) + wT * top[c] + (64 - wL - wT) * v + 32) >> 6;
      }
    }
  } else {
    static const i8 ang[35] = {0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26,
                               -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32};
    static const i16 inv[35] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -4096, -1638, -910, -630, -482, -390, -315,
                                -256, -315, -390, -482, -630, -910, -1638, -4096, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool ver = mode >= 18;
    int a = ang[mode], W = ver ? w : h, H = ver ? h : w;
    u8 rb[3 * 64 + 32];
    u8* ref = rb + 72;  // ref[0] = corner
    if (ver) memcpy(ref, b + L, L + 1);
    else for (int i = 0; i <= L; i++) ref[i] = b[L - i];
    memset(ref + L + 1, ref[L], 8);
    if (a < 0) {
      int lo = (H * a) >> 5;
      for (int i = -1; i >= lo - 1; i--) {
        int k = std::min((i * inv[mode] + 128) >> 8, L);
        ref[i] = ver ? b[L - k] : b[L + k];
      }
      ref[lo - 2] = ref[lo - 1];
    } else ref[-1] = ref[0];
    u8 tmp[64 * 64];
    u8* o = ver ? dst : tmp;
    int os = ver ? ds : 64;
    for (int r = 0; r < H; r++) {
      int p = (r + 1) * a, ii = p >> 5, fr = p & 31;
      const u8* q = ref + ii + 1;
      u8* d = o + r * os;
      if (!fr) memcpy(d, q, W);
      else if (pl == 0) {
        int t = fr, g = 32 - fr;
        int c0 = -((t * g * g + 512) >> 10), c3 = -((t * t * g + 512) >> 10);
        int c1, c2;
        // Keys cubic, normalised to 64
        if (t <= 16) { c2 = (t * (32 * 32 + 4 * 32 * t - 3 * t * t) + 512) >> 10; c1 = 64 - c0 - c2 - c3; }
        else { c1 = (g * (32 * 32 + 4 * 32 * g - 3 * g * g) + 512) >> 10; c2 = 64 - c0 - c1 - c3; }
        for (int c = 0; c < W; c++) d[c] = clip8((c0 * q[c - 1] + c1 * q[c] + c2 * q[c + 1] + c3 * q[c + 2] + 32) >> 6);
      } else
        for (int c = 0; c < W; c++) d[c] = ((32 - fr) * q[c] + fr * q[c + 1] + 16) >> 5;
    }
    if (a == 0 && lw + lh <= 9) {  // smooth the edge that the direction does not follow
      for (int r = 0; r < H; r++) {
        int e = (ver ? left(r) : top[r]) - b[L];
        for (int c = 0; c < W && c < 16; c++) {
          int wl = 32 >> std::min(31, (c << 1) >> scale);
          if (!wl) break;
          o[r * os + c] = clip8(o[r * os + c] + ((wl * e + 32) >> 6));
        }
      }
    }
    if (!ver) for (int r = 0; r < h; r++) for (int c = 0; c < w; c++) dst[r * ds + c] = tmp[c * 64 + r];
  }
}

// Predict chroma from the already-decoded luma of the same block (linear model fitted on the border).
void predLM(Frame& f, const CU& u, int pl, u8* dst, int ds) {
  int w = 1 << (u.lw - 1), h = 1 << (u.lh - 1), x = u.x >> 1, y = u.y >> 1;
  const Plane &Y = f.pl[0], &C = f.pl[pl];
  auto ds2 = [&](int cx, int cy) {
    const u8* p = Y.p + 2 * cy * Y.st + 2 * cx;
    int xm = cx > 0 ? -1 : 0;
    return (p[xm] + 2 * p[0] + p[1] + p[Y.st + xm] + 2 * p[Y.st] + p[Y.st + 1] + 4) >> 3;
  };
  int64_t n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  auto add = [&](int cx, int cy) {
    int a = ds2(cx, cy), b = C.p[cy * C.st + cx];
    n++; sx += a; sy += b; sxx += a * a; sxy += a * b;
  };
  if (y > 0) for (int i = 0; i < w; i++) add(x + i, y - 1);
  if (x > 0) for (int i = 0; i < h; i++) add(x - 1, y + i);
  int a = 0, b = 128;
  if (n) {
    int64_t den = n * sxx - sx * sx, num = n * sxy - sx * sy;
    if (den > n * n / 2) a = (int)std::max<int64_t>(-1024, std::min<int64_t>(1023, num * 256 / den));
    b = (int)((sy * 256 - a * sx) / n);  // 8 fractional bits
  } else b = 128 * 256;
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) dst[r * ds + c] = clip8((a * ds2(x + c, y + r) + b + 128) >> 8);
}

// ---------------------------------------------------------------- inter
static const i16 kLumaF[4][8] = {{0, 0, 0, 64, 0, 0, 0, 0}, {-1, 4, -10, 58, 17, -5, 1, 0}, {-1, 4, -11, 40, 40, -11, 4, -1}, {0, 1, -5, 17, 58, -10, 4, -1}};
static const i16 kChromaF[8][4] = {{0, 64, 0, 0}, {-2, 58, 10, -2}, {-4, 54, 16, -2}, {-6, 46, 28, -4}, {-4, 36, 36, -4}, {-4, 28, 46, -6}, {-2, 16, 54, -4}, {-2, 10, 58, -2}};

template <int N, class S> static INL void filt(const S* __restrict s, int step, int st, i16* __restrict d, int ds, int w, int h, const i16* c, int sh) {
  s -= (N / 2 - 1) * step;
  for (int y = 0; y < h; y++, s += st, d += ds) {
    if (N == 8) {
      const int c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5], c6 = c[6], c7 = c[7];
      if (sh == 0)
        for (int x = 0; x < w; x++)
          d[x] = (i16)(c0 * s[x] + c1 * s[x + step] + c2 * s[x + 2 * step] + c3 * s[x + 3 * step] + c4 * s[x + 4 * step] + c5 * s[x + 5 * step] + c6 * s[x + 6 * step] + c7 * s[x + 7 * step]);
      else
        for (int x = 0; x < w; x++)
          d[x] = (i16)((c0 * s[x] + c1 * s[x + step] + c2 * s[x + 2 * step] + c3 * s[x + 3 * step] + c4 * s[x + 4 * step] + c5 * s[x + 5 * step] + c6 * s[x + 6 * step] + c7 * s[x + 7 * step]) >> 6);
    } else {
      const int c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
      if (sh == 0)
        for (int x = 0; x < w; x++) d[x] = (i16)(c0 * s[x] + c1 * s[x + step] + c2 * s[x + 2 * step] + c3 * s[x + 3 * step]);
      else
        for (int x = 0; x < w; x++) d[x] = (i16)((c0 * s[x] + c1 * s[x + step] + c2 * s[x + 2 * step] + c3 * s[x + 3 * step]) >> 6);
    }
  }
}
template <int N> static INL void mcAny(const u8* s, int st, int fx, int fy, const i16* cx, const i16* cy, int w, int h, i16* d, int ds) {
  if (!fx && !fy) {
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) d[y * ds + x] = s[y * st + x] << 6;
  } else if (!fy) filt<N, u8>(s, 1, st, d, ds, w, h, cx, 0);
  else if (!fx) filt<N, u8>(s, st, st, d, ds, w, h, cy, 0);
  else {
    i16 t[(64 + 8) * 64];
    filt<N, u8>(s - (N / 2 - 1) * st, 1, st, t, 64, w, h + N - 1, cx, 0);
    filt<N, i16>(t + (N / 2 - 1) * 64, 64, 64, d, ds, w, h, cy, 6);
  }
}
static INL Mv clampMv(const Plane& r, int x, int y, Mv m) {
  Mv o;
  o.x = clip3((-72 - x) * 4, (r.w + 8 - x) * 4, m.x);
  o.y = clip3((-72 - y) * 4, (r.h + 8 - y) * 4, m.y);
  return o;
}
void mcLuma(const Plane& r, int x, int y, int w, int h, Mv m, i16* d, int ds) {
  m = clampMv(r, x, y, m);
  mcAny<8>(r.p + (y + (m.y >> 2)) * r.st + x + (m.x >> 2), r.st, m.x & 3, m.y & 3, kLumaF[m.x & 3], kLumaF[m.y & 3], w, h, d, ds);
}
void predInter(Frame* const refs[2][MAXREF], const Motion& mo, int x, int y, int w, int h, u8* dy, int sy, u8* du, u8* dv, int sc) {
  alignas(32) i16 t[2][64 * 64];
  int l0 = mo.ref[0] >= 0 ? 0 : 1;
  bool bi = mo.ref[0] >= 0 && mo.ref[1] >= 0;
  for (int p = 0; p < 3; p++) {
    u8* d = p == 0 ? dy : p == 1 ? du : dv;
    if (!d) continue;
    int st = p ? sc : sy, pw = p ? w >> 1 : w, ph = p ? h >> 1 : h;
    for (int l = l0; l <= (bi ? 1 : l0); l++) {
      const Frame& r = *refs[l][(int)mo.ref[l]];
      if (!p) mcLuma(r.pl[0], x, y, w, h, mo.mv[l], t[l], 64);
      else {
        Mv m = clampMv(r.pl[0], x, y, mo.mv[l]);
        const Plane& c = r.pl[p];
        mcAny<4>(c.p + ((y >> 1) + (m.y >> 3)) * c.st + (x >> 1) + (m.x >> 3), c.st, m.x & 7, m.y & 7, kChromaF[m.x & 7], kChromaF[m.y & 7], pw, ph, t[l], 64);
      }
    }
    if (bi)
      for (int j = 0; j < ph; j++) {
        const i16 *a = t[0] + j * 64, *b = t[1] + j * 64;
        for (int i = 0; i < pw; i++) d[j * st + i] = clip8((a[i] + b[i] + 64) >> 7);
      }
    else
      for (int j = 0; j < ph; j++) {
        const i16* a = t[l0] + j * 64;
        for (int i = 0; i < pw; i++) d[j * st + i] = clip8((a[i] + 32) >> 6);
      }
  }
}

static Mv scaleMv(Mv m, int num, int den) {
  if (num == den || !den) return m;
  num = clip3(-128, 127, num); den = clip3(-128, 127, den);
  int s = clip3(-4096, 4095, (num * 256 + (den > 0 ? den : -den) / 2 * (num > 0 ? 1 : -1)) / den);
  auto f = [&](int v) { int p = v * s; return (i16)clip3(-32768, 32767, p >= 0 ? (p + 127) >> 8 : -((-p + 127) >> 8)); };
  Mv o; o.x = f(m.x); o.y = f(m.y);
  return o;
}
// motion of the reference picture at the same place, scaled to our distances
static bool temporalMv(const FrameCtx& fc, int x, int y, int w, int h, int list, int ref, Mv& out) {
  const Frame& f = *fc.f;
  int cl = f.nref[1] ? 1 : 0;
  Frame* col = fc.refs[cl][0];
  if (!col || col->isI) return false;
  for (int k = 0; k < 2; k++) {
    int px = k ? x + w / 2 : x + w, py = k ? y + h / 2 : y + h;
    if (px >= f.w || py >= f.h || (py >> 6) != (y >> 6)) continue;
    const CU& c = col->cu[(py >> 3) * f.cw + (px >> 3)];
    if (c.intra) continue;
    int l = c.m.ref[list] >= 0 ? list : 1 - list;
    if (c.m.ref[l] < 0) continue;
    out = scaleMv(c.m.mv[l], f.poc - f.refPoc[list][ref], col->poc - col->refPoc[l][(int)c.m.ref[l]]);
    return true;
  }
  return false;
}
static int spatialNb(const FrameCtx& fc, int x, int y, int w, int h, const CU** o) {
  Frame& f = *fc.f;
  int n = 0;
  auto get = [&](int nx, int ny, bool direct) {
    const CU* c = nullptr;
    if (direct ? (nx >= 0 && ny >= 0) : availZ(f, x, y, nx, ny)) { c = &f.at(nx, ny); if (c->intra) c = nullptr; }
    o[n++] = c;
  };
  get(x - 1, y + h - 1, true);
  get(x + w - 1, y - 1, true);
  get(x + w, y - 1, false);
  get(x - 1, y + h, false);
  get(x - 1, y - 1, true);
  return n;
}
int buildMerge(const FrameCtx& fc, int x, int y, int w, int h, Motion* out) {
  const Frame& f = *fc.f;
  int n = 0;
  auto add = [&](const Motion& m) {
    for (int i = 0; i < n; i++) if (out[i] == m) return;
    if (n < NMERGE) out[n++] = m;
  };
  const CU* nb[5];
  spatialNb(fc, x, y, w, h, nb);
  for (int i = 0; i < 5 && n < 4; i++) if (nb[i]) add(nb[i]->m);
  Motion t;
  if (temporalMv(fc, x, y, w, h, 0, 0, t.mv[0])) t.ref[0] = 0;
  if (f.nref[1] && !fc.sameLists && temporalMv(fc, x, y, w, h, 1, 0, t.mv[1])) t.ref[1] = 0;
  if (t.ref[0] >= 0 || t.ref[1] >= 0) add(t);
  if (n >= 2) {  // average of the two strongest candidates
    Motion a = out[0], b = out[1], m;
    for (int l = 0; l < 2; l++) {
      if (a.ref[l] >= 0 && b.ref[l] >= 0) {
        m.ref[l] = a.ref[l];
        m.mv[l].x = (a.mv[l].x + b.mv[l].x + 1) >> 1; m.mv[l].y = (a.mv[l].y + b.mv[l].y + 1) >> 1;
      } else if (a.ref[l] >= 0) m.ref[l] = a.ref[l], m.mv[l] = a.mv[l];
      else if (b.ref[l] >= 0) m.ref[l] = b.ref[l], m.mv[l] = b.mv[l];
    }
    add(m);
  }
  for (int r = 0; n < NMERGE && r < std::max(f.nref[0], f.nref[1]); r++) {
    Motion z;
    if (r < f.nref[0]) z.ref[0] = r;
    if (r < f.nref[1] && !fc.sameLists) z.ref[1] = r;
    add(z);
  }
  int k = n;
  while (n < NMERGE) { out[n] = out[0]; n++; }
  return k;
}
void buildMvp(const FrameCtx& fc, int x, int y, int w, int h, int list, int ref, Mv out[2]) {
  const Frame& f = *fc.f;
  int n = 0, want = f.refPoc[list][ref];
  auto add = [&](Mv m) { if (n < 2 && !(n == 1 && out[0] == m)) out[n++] = m; };
  const CU* nb[5];
  spatialNb(fc, x, y, w, h, nb);
  for (int i = 0; i < 5 && n < 2; i++)
    if (nb[i]) for (int k = 0; k < 2; k++) {
      int l = k ? 1 - list : list, r = nb[i]->m.ref[l];
      if (r >= 0 && f.refPoc[l][r] == want) { add(nb[i]->m.mv[l]); break; }
    }
  Mv t;
  if (n < 2 && temporalMv(fc, x, y, w, h, list, ref, t)) add(t);
  for (int i = 0; i < 5 && n < 2; i++)
    if (nb[i]) for (int k = 0; k < 2; k++) {
      int l = k ? 1 - list : list, r = nb[i]->m.ref[l];
      if (r >= 0) { add(scaleMv(nb[i]->m.mv[l], f.poc - want, f.poc - f.refPoc[l][r])); break; }
    }
  while (n < 2) out[n++] = Mv();
}

void reconCU(FrameCtx& fc, const CU& u, const i16* cy, const i16* cb, const i16* cr) {
  Frame& f = *fc.f;
  int w = 1 << u.lw, h = 1 << u.lh;
  u8* Y = f.pl[0].p + u.y * f.pl[0].st + u.x;
  int cst = f.pl[1].st;
  u8* C[2] = {f.pl[1].p + (u.y >> 1) * cst + (u.x >> 1), f.pl[2].p + (u.y >> 1) * cst + (u.x >> 1)};
  if (!u.intra) predInter(fc.refs, u.m, u.x, u.y, w, h, Y, f.pl[0].st, C[0], C[1], cst);
  if (u.intra || (u.cbf & 15))
    forTU(u, [&](int i, int x, int y, int lw, int lh) {
      u8* d = f.pl[0].p + y * f.pl[0].st + x;
      if (u.intra) predIntra(f, u, 0, x, y, lw, lh, u.mode[u.lw == 3 && u.lh == 3 ? i : 0], d, f.pl[0].st);
      if ((u.cbf >> i) & 1) addResidual(d, f.pl[0].st, cy + (y & 63) * 64 + (x & 63), 64, lw, lh, u.tx[i], u.qp);
    });
  int off = (u.y & 63) / 2 * 32 + (u.x & 63) / 2;
  for (int p = 1; p < 3; p++) {
    if (u.intra) {
      if (u.cmode == 0) predLM(f, u, p, C[p - 1], cst);
      else predIntra(f, u, p, u.x >> 1, u.y >> 1, u.lw - 1, u.lh - 1, chromaMode(u), C[p - 1], cst);
    }
    if ((u.cbf >> (3 + p)) & 1) addResidual(C[p - 1], cst, (p == 1 ? cb : cr) + off, 32, u.lw - 1, u.lh - 1, 0, chromaQp(u.qp));
  }
}

// ---------------------------------------------------------------- deblocking (all block edges on the 8x8 grid)
static const u8 kTc[54] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                           2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24};
static const u8 kBeta[52] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                             16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64};
static int edgeStrength(const Frame& f, const CU& a, const CU& b, bool cuEdge) {
  if (a.intra || b.intra) return 2;
  if ((a.cbf & 15) || (b.cbf & 15)) return 1;
  if (!cuEdge) return 0;
  int pa[2], pb[2]; Mv ma[2], mb[2];
  for (int l = 0; l < 2; l++) {
    pa[l] = a.m.ref[l] >= 0 ? f.refPoc[l][(int)a.m.ref[l]] : -9999; ma[l] = a.m.ref[l] >= 0 ? a.m.mv[l] : Mv();
    pb[l] = b.m.ref[l] >= 0 ? f.refPoc[l][(int)b.m.ref[l]] : -9999; mb[l] = b.m.ref[l] >= 0 ? b.m.mv[l] : Mv();
  }
  auto far = [](Mv p, Mv q) { return std::abs(p.x - q.x) >= 4 || std::abs(p.y - q.y) >= 4; };
  bool same = pa[0] == pb[0] && pa[1] == pb[1] && !far(ma[0], mb[0]) && !far(ma[1], mb[1]);
  bool cross = pa[0] == pb[1] && pa[1] == pb[0] && !far(ma[0], mb[1]) && !far(ma[1], mb[0]);
  return !(same || cross);
}
static void lumaEdge4(u8* p, int s, int o, int qp, int bs) {  // s: across the edge, o: along it
  int beta = kBeta[std::min(qp, 51)], tc = kTc[std::min(qp + 2 * (bs - 1), 53)];
  if (!tc) return;
  auto dd = [&](const u8* q, int d) { return std::abs(q[2 * d] - 2 * q[d] + q[0]); };
  const u8 *l0 = p, *l3 = p + 3 * o;
  int dp0 = dd(l0 - s, -s), dp3 = dd(l3 - s, -s), dq0 = dd(l0, s), dq3 = dd(l3, s);
  int d = dp0 + dp3 + dq0 + dq3;
  if (d >= beta) return;
  auto strong = [&](const u8* l, int dpq) {
    return 2 * dpq < (beta >> 2) && std::abs(l[-4 * s] - l[-s]) + std::abs(l[0] - l[3 * s]) < (beta >> 3) && std::abs(l[-s] - l[0]) < ((5 * tc + 1) >> 1);
  };
  bool st = strong(l0, dp0 + dq0) && strong(l3, dp3 + dq3);
  bool ep = dp0 + dp3 < ((beta + (beta >> 1)) >> 3), eq = dq0 + dq3 < ((beta + (beta >> 1)) >> 3);
  for (int i = 0; i < 4; i++, p += o) {
    int p0 = p[-s], p1 = p[-2 * s], p2 = p[-3 * s], p3 = p[-4 * s], q0 = p[0], q1 = p[s], q2 = p[2 * s], q3 = p[3 * s];
    if (st) {
      int t = 2 * tc;
      p[-s] = clip3(p0 - t, p0 + t, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
      p[-2 * s] = clip3(p1 - t, p1 + t, (p2 + p1 + p0 + q0 + 2) >> 2);
      p[-3 * s] = clip3(p2 - t, p2 + t, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
      p[0] = clip3(q0 - t, q0 + t, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
      p[s] = clip3(q1 - t, q1 + t, (p0 + q0 + q1 + q2 + 2) >> 2);
      p[2 * s] = clip3(q2 - t, q2 + t, (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3);
    } else {
      int dl = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
      if (std::abs(dl) >= tc * 10) continue;
      dl = clip3(-tc, tc, dl);
      p[-s] = clip8(p0 + dl); p[0] = clip8(q0 - dl);
      if (ep) p[-2 * s] = clip8(p1 + clip3(-(tc >> 1), tc >> 1, (((p2 + p0 + 1) >> 1) - p1 + dl) >> 1));
      if (eq) p[s] = clip8(q1 + clip3(-(tc >> 1), tc >> 1, (((q2 + q0 + 1) >> 1) - q1 - dl) >> 1));
    }
  }
}
void deblock(Frame& f) {
  for (int dir = 0; dir < 2; dir++)
    for (int cy = 0; cy < f.ch; cy++)
      for (int cx = 0; cx < f.cw; cx++) {
        if (dir == 0 ? cx == 0 : cy == 0) continue;
        const CU& b = f.cu[cy * f.cw + cx];
        int pos = dir == 0 ? cx * 8 - b.x : cy * 8 - b.y, l = dir == 0 ? b.lw : b.lh;
        bool cuEdge = pos == 0;
        if (!cuEdge) {
          int tl = l == 6 ? 5 : (b.lw < 6 && b.lh < 6 && b.tuSplit) ? l - 1 : l;
          if (pos & ((1 << tl) - 1)) continue;
          if (!b.intra && !(b.cbf & 15)) continue;
        }
        const CU& a = dir == 0 ? f.cu[cy * f.cw + cx - 1] : f.cu[(cy - 1) * f.cw + cx];
        int bs = edgeStrength(f, a, b, cuEdge);
        if (!bs) continue;
        int st = f.pl[0].st, qp = (a.qp + b.qp + 1) >> 1;
        u8* p = f.pl[0].p + cy * 8 * st + cx * 8;
        int s = dir == 0 ? 1 : st, o = dir == 0 ? st : 1;
        lumaEdge4(p, s, o, qp, bs);
        lumaEdge4(p + 4 * o, s, o, qp, bs);
        if (bs == 2 && !((dir == 0 ? cx : cy) & 1)) {
          int tc = kTc[std::min(chromaQp(qp) + 2, 53)];
          for (int c = 1; c < 3; c++) {
            int cs = f.pl[c].st;
            u8* q = f.pl[c].p + cy * 4 * cs + cx * 4;
            int s2 = dir == 0 ? 1 : cs, o2 = dir == 0 ? cs : 1;
            for (int i = 0; i < 4; i++, q += o2) {
              int d = clip3(-tc, tc, ((q[0] - q[-s2]) * 4 + q[-2 * s2] - q[s2] + 4) >> 3);
              q[-s2] = clip8(q[-s2] + d); q[0] = clip8(q[0] - d);
            }
          }
        }
      }
}

// ---------------------------------------------------------------- trained starting probabilities (see tools/train.py)
#include "init.inc"
Ctxs::Ctxs(bool intra) {
  enum { N = offsetof(Ctxs, sigM) / sizeof(Ctx), M = (sizeof(Ctxs) - offsetof(Ctxs, sigM)) / sizeof(int) };
  static_assert(sizeof(kInitP[0]) == N && sizeof(kInitM[0]) == M * sizeof(i16), "init.inc does not match the context layout; retrain");
  Ctx* c = (Ctx*)this; int* m = (int*)&sigM;
  for (int i = 0; i < N; i++) { c[i].a = c[i].b = kInitP[!intra][i] << 8 | 128; c[i].n = 6; }
  for (int i = 0; i < M; i++) m[i] = kInitM[!intra][i] * 4;
}

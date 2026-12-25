#include <map>
#include "codec.hpp"
#include "sched.hpp"
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {
// ---------------------------------------------------------------- distortion kernels
int sadBlk(const u8* a, int sa, const u8* b, int sb, int w, int h) {
#ifdef __AVX2__
  __m256i t = _mm256_setzero_si256();
  if (w >= 32) {
    for (int y = 0; y < h; y++, a += sa, b += sb)
      for (int x = 0; x < w; x += 32) t = _mm256_add_epi64(t, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i*)(a + x)), _mm256_loadu_si256((const __m256i*)(b + x))));
  } else if (w == 16) {
    for (int y = 0; y < h; y += 2, a += 2 * sa, b += 2 * sb) {
      __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)a)), _mm_loadu_si128((const __m128i*)(a + sa)), 1);
      __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)b)), _mm_loadu_si128((const __m128i*)(b + sb)), 1);
      t = _mm256_add_epi64(t, _mm256_sad_epu8(p, q));
    }
  } else {
    __m128i s = _mm_setzero_si128();
    for (int y = 0; y < h; y++, a += sa, b += sb)
      s = _mm_add_epi64(s, _mm_sad_epu8(_mm_loadl_epi64((const __m128i*)a), _mm_loadl_epi64((const __m128i*)b)));
    return _mm_cvtsi128_si32(s);
  }
  __m128i s = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
  return _mm_cvtsi128_si32(s) + (int)_mm_extract_epi32(s, 2);
#else
  int s = 0;
  for (int y = 0; y < h; y++, a += sa, b += sb) for (int x = 0; x < w; x++) s += std::abs(a[x] - b[x]);
  return s;
#endif
}
#ifdef __AVX2__
INL void had8(__m256i r[8]) {
  __m256i a[8], b[8];
  for (int i = 0; i < 4; i++) { a[i] = _mm256_add_epi16(r[i], r[i + 4]); a[i + 4] = _mm256_sub_epi16(r[i], r[i + 4]); }
  for (int j = 0; j < 8; j += 4) for (int i = 0; i < 2; i++) { b[j + i] = _mm256_add_epi16(a[j + i], a[j + i + 2]); b[j + i + 2] = _mm256_sub_epi16(a[j + i], a[j + i + 2]); }
  for (int j = 0; j < 8; j += 2) { r[j] = _mm256_add_epi16(b[j], b[j + 1]); r[j + 1] = _mm256_sub_epi16(b[j], b[j + 1]); }
}
INL void tr8(__m256i r[8]) {
  __m256i a[8], b[8];
  for (int i = 0; i < 4; i++) { a[2 * i] = _mm256_unpacklo_epi16(r[2 * i], r[2 * i + 1]); a[2 * i + 1] = _mm256_unpackhi_epi16(r[2 * i], r[2 * i + 1]); }
  for (int j = 0; j < 8; j += 4) {
    b[j] = _mm256_unpacklo_epi32(a[j], a[j + 2]); b[j + 1] = _mm256_unpackhi_epi32(a[j], a[j + 2]);
    b[j + 2] = _mm256_unpacklo_epi32(a[j + 1], a[j + 3]); b[j + 3] = _mm256_unpackhi_epi32(a[j + 1], a[j + 3]);
  }
  for (int i = 0; i < 4; i++) { r[2 * i] = _mm256_unpacklo_epi64(b[i], b[i + 4]); r[2 * i + 1] = _mm256_unpackhi_epi64(b[i], b[i + 4]); }
}
INL int had8sum(__m256i r[8]) {
  had8(r); tr8(r); had8(r);
  __m256i s = _mm256_setzero_si256(), one = _mm256_set1_epi16(1);
  for (int i = 0; i < 8; i++) s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_abs_epi16(r[i]), one));
  __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e)); t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1));
  return _mm_cvtsi128_si32(t);
}
#endif
// Hadamard-transformed difference between a 16-bit target and an 8-bit prediction; w,h multiples of 8 (or 4x4 multiples of 4 in plain C)
int satd(const i16* a, int sa, const u8* b, int sb, int w, int h) {
  int sum = 0;
#ifdef __AVX2__
  for (int y = 0; y < h; y += 8) {
    int x = 0;
    for (; x + 16 <= w; x += 16) {
      __m256i r[8];
      for (int i = 0; i < 8; i++)
        r[i] = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(a + (y + i) * sa + x)), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b + (y + i) * sb + x))));
      sum += had8sum(r);
    }
    if (x < w) {
      __m256i r[8];
      if (h - y >= 16) {
        for (int i = 0; i < 8; i++) {
          __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(a + (y + i) * sa + x))), _mm_loadu_si128((const __m128i*)(a + (y + i + 8) * sa + x)), 1);
          __m128i q = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(b + (y + i) * sb + x)), _mm_loadl_epi64((const __m128i*)(b + (y + i + 8) * sb + x)));
          r[i] = _mm256_sub_epi16(p, _mm256_cvtepu8_epi16(q));
        }
        sum += had8sum(r);
        if (w == 8) y += 8;
      } else {
        for (int i = 0; i < 8; i++)
          r[i] = _mm256_castsi128_si256(_mm_sub_epi16(_mm_loadu_si128((const __m128i*)(a + (y + i) * sa + x)), _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(b + (y + i) * sb + x)))));
        for (int i = 0; i < 8; i++) r[i] = _mm256_inserti128_si256(r[i], _mm_setzero_si128(), 1);
        sum += had8sum(r);
      }
    }
  }
  return (sum + 2) >> 2;
#else
  for (int y = 0; y < h; y += 8) for (int x = 0; x < w; x += 8) {
    int m[8][8];
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) m[i][j] = a[(y + i) * sa + x + j] - b[(y + i) * sb + x + j];
    for (int p = 0; p < 2; p++) for (int i = 0; i < 8; i++)
      for (int s = 4; s; s >>= 1) for (int j = 0; j < 8; j++) if (!(j & s)) {
        int &u = p ? m[j][i] : m[i][j], &v = p ? m[j + s][i] : m[i][j + s], t = u; u = t + v; v = t - v;
      }
    for (int i = 0; i < 64; i++) sum += std::abs(m[i >> 3][i & 7]);
  }
  return (sum + 2) >> 2;
#endif
}
int satd4(const i16* a, int sa, const u8* b, int sb) {
  int m[4][4], s = 0;
  for (int i = 0; i < 4; i++) {
    int d[4]; for (int j = 0; j < 4; j++) d[j] = a[i * sa + j] - b[i * sb + j];
    int p = d[0] + d[1], q = d[0] - d[1], r = d[2] + d[3], t = d[2] - d[3];
    m[i][0] = p + r; m[i][1] = q + t; m[i][2] = p - r; m[i][3] = q - t;
  }
  for (int j = 0; j < 4; j++) {
    int p = m[0][j] + m[1][j], q = m[0][j] - m[1][j], r = m[2][j] + m[3][j], t = m[2][j] - m[3][j];
    s += std::abs(p + r) + std::abs(q + t) + std::abs(p - r) + std::abs(q - t);
  }
  return (s + 1) >> 1;
}
int64_t sse(const u8* a, int sa, const u8* b, int sb, int w, int h) {
  int64_t s = 0;
  for (int y = 0; y < h; y++, a += sa, b += sb) { int r = 0; for (int x = 0; x < w; x++) { int d = a[x] - b[x]; r += d * d; } s += r; }
  return s;
}
struct DctHalf { float v[4][2][32][16], h[4][2][16][16]; DctHalf() {  // even/odd halves of the DCT
  for (int l = 0; l < 4; l++) { int N = 4 << l; for (int k = 0; k < N; k++) for (int n = 0; n < N / 2; n++) { v[l][0][k][n] = X.f[0][l][k][n]; h[l][k & 1][n][k >> 1] = X.f[0][l][k][n]; } } } };
const DctHalf& half() { static const DctHalf d; return d; }
template <int W> void fwdT(const i16* __restrict r, int rs, int lh, int tx, float* __restrict out) {
  const int h = 1 << lh, lw = W == 4 ? 2 : W == 8 ? 3 : W == 16 ? 4 : 5;
  alignas(32) float t[32][W];
  if (txV(tx) == 0) {
    const DctHalf& H = half();
    alignas(32) float e[2][16][W];
    for (int y = 0; y < h / 2; y++) { const i16 *a = r + y * rs, *b = r + (h - 1 - y) * rs; for (int x = 0; x < W; x++) { e[0][y][x] = (float)(a[x] + b[x]); e[1][y][x] = (float)(a[x] - b[x]); } }
    for (int k = 0; k < h; k++) {
      const float* m = H.v[lh - 2][0][k]; const auto& s = e[k & 1];
      alignas(32) float d[W]; for (int x = 0; x < W; x++) d[x] = s[0][x] * m[0] + s[1][x] * m[1];
      for (int y = 2; y < h / 2; y += 2) for (int x = 0; x < W; x++) d[x] += s[y][x] * m[y] + s[y + 1][x] * m[y + 1];
      memcpy(t[k], d, sizeof d);
    }
    for (int k = 0; k < h; k++) {
      alignas(32) float o[2][W / 2] = {};
      const auto &h0 = H.h[lw - 2][0], &h1 = H.h[lw - 2][1];
      for (int x = 0; x < W / 2; x++) { float p = t[k][x] + t[k][W - 1 - x], q = t[k][x] - t[k][W - 1 - x]; for (int l = 0; l < W / 2; l++) { o[0][l] += p * h0[x][l]; o[1][l] += q * h1[x][l]; } }
      for (int l = 0; l < W / 2; l++) { out[k * W + 2 * l] = o[0][l]; out[k * W + 2 * l + 1] = o[1][l]; }
    }
    return;
  }
  const auto& fv = X.f[txV(tx)][lh - 2]; const auto& fh = X.ft[txH(tx)][lw - 2];
  for (int k = 0; k < h; k++) { alignas(32) float d[W] = {}; for (int y = 0; y < h; y++) { float c = fv[k][y]; const i16* s = r + y * rs; for (int x = 0; x < W; x++) d[x] += s[x] * c; } memcpy(t[k], d, sizeof d); }
  for (int k = 0; k < h; k++) { alignas(32) float d[W] = {}; for (int x = 0; x < W; x++) { float c = t[k][x]; for (int l = 0; l < W; l++) d[l] += fh[x][l] * c; } memcpy(out + k * W, d, sizeof d); }
}
void fwdTx(const i16* r, int rs, int lw, int lh, int tx, float* out) {  // out: packed w*h, orthonormal
  if (lw == 2) fwdT<4>(r, rs, lh, tx, out); else if (lw == 3) fwdT<8>(r, rs, lh, tx, out); else if (lw == 4) fwdT<16>(r, rs, lh, tx, out); else fwdT<32>(r, rs, lh, tx, out);
}
void buildSub(Frame& f) {  // quarter-pel planes for motion search
  const Plane& P = f.pl[0];
  const int M = 80;
  int st = P.st, W = P.w + 2 * M, rows = 16;
  for (int i = 1; i < 16; i++) f.sub[i].resize(P.buf.size());
  std::vector<i16> t((size_t)W * rows);
  for (int fy = 0; fy < 4; fy++) for (int fx = 0; fx < 4; fx++) {
    if (!(fx | fy)) continue;
    u8* o = f.sub[fy * 4 + fx].data() + PAD * st + PAD;
    for (int y = -M; y < P.h + M; y += rows) {
      int h = std::min(rows, P.h + M - y);
      for (int x = -M; x < P.w + M; x += 64) {
        int w = std::min(64, P.w + M - x);
        i16 b[16 * 64]; Mv m; m.x = fx; m.y = fy;
        // position is inside the padding, so bypass the clamp by shifting the plane origin
        Plane q; q.w = 1 << 20; q.h = 1 << 20; q.st = st; q.p = P.p + y * st + x;
        mcLuma(q, 0, 0, w, h, m, b, 64);
        for (int j = 0; j < h; j++) { u8* d = o + (y + j) * st + x; for (int i = 0; i < w; i++) d[i] = clip8((b[j * 64 + i] + 32) >> 6); }
      }
    }
  }
}

// ---------------------------------------------------------------- per-frame encoder
struct Trial {
  CU u;
  double J = 1e30;
  alignas(32) i16 cy[64 * 64], cb[32 * 32], cr[32 * 32];
};
struct Save {
  u8 y[64 * 64], c[2][32 * 32];
  i16 cy[64 * 64], cc[2][32 * 32];
  CU cu[64];
};

struct FrameEnc {
  FrameCtx fc; Frame& f; const Frame& org; const FrameHdr& h; const EncCfg& cfg; Ctxs& t;
  const std::vector<float>* dqp;  // per 16x16
  Enc ac; QpState q; QpState q0;
  double lamF, lam, lamS, wgt = 1; int curQp = 30; double wc = 1;
  float step[3], inv[3];
  alignas(32) i16 cy[64 * 64], cb[32 * 32], cr[32 * 32];
  alignas(32) i16 oy[64 * 64], oc[2][32 * 32];
  std::unique_ptr<Trial> tr[3];
  std::unique_ptr<Save> sv[4];
  Mv seed[4][2][MAXREF];
  u32 mvCost[2][17];
  int sp;

  FrameEnc(FrameCtx& c, const Frame& o, const FrameHdr& hd, const EncCfg& cf, Ctxs& ctx, const std::vector<float>* dq, double lamMul)
      : fc(c), f(*c.f), org(o), h(hd), cfg(cf), t(ctx), dqp(dq), sp(cf.speed) {
    lamF = lamMul * std::pow(2.0, (h.qp - 12) / 3.0);
    q.last = h.qp; q0.last = h.qp;
    for (auto& x : tr) x.reset(new Trial);
    for (auto& x : sv) x.reset(new Save);
  }
  void setQp(int qp) {
    if (qp == curQp && lam > 0 && step[0] > 0) return;
    curQp = qp;
    wgt = std::pow(2.0, (h.qp - qp) / 3.0);
    lam = lamF / wgt; lamS = std::sqrt(lam);
    int qc = chromaQp(qp);
    wc = std::pow(2.0, (qp - qc) / 3.0);
    for (int p = 0; p < 3; p++) { step[p] = std::pow(2.0, ((p ? qc : qp) + 1 - 4) / 6.0); inv[p] = 1 / step[p]; }
  }
  int qpAt(int x, int y, int ls) {
    if (!dqp) return h.qp;
    int bw = (f.w + 15) >> 4, bh = (f.h + 15) >> 4, n = std::max(1, 1 << (std::max(ls, h.qgLog) - 4)), k = 0; double s = 0;
    int bx = (x >> 4) & ~(n - 1), by = (y >> 4) & ~(n - 1);
    for (int j = by; j < std::min(by + n, bh); j++) for (int i = bx; i < std::min(bx + n, bw); i++) s += (*dqp)[j * bw + i], k++;
    return clip3(1, 51, h.qp + (int)std::floor(s / k + 0.5));
  }
  double bits(u32 n) const { return n * (1.0 / 1024); }
  u32 hdrBits(CU u) { Est e; Syn<Est> s(e, t, fc, q0, h.qgLog); s.pred(u); return e.n; }

  // Rate-distortion optimised quantisation. Returns cost in units of step^2 (rate weighted by ln); 1e30 if all zero.
  double rdoq(const float* c, int lw, int lh, int pl, double ln, float iv, i16* lev, int st, double& zeroCost) {
    const u16* sc = X.scan[lw - 2][lh - 2];
    int w = 1 << lw, h_ = 1 << lh, n = w * h_, pc = pl > 0;
    alignas(32) float a[1024];
    float mx = 0, e2 = 0;
    for (int i = 0; i < n; i++) { float v = std::fabs(c[i]) * iv; a[i] = v; mx = std::max(mx, v); e2 += v * v; }
    zeroCost = e2;
    if (mx < 0.55f) return 1e30;
    int last = n - 1;
    while (a[(sc[last] >> 8) * w + (sc[last] & 255)] < 0.55f) last--;
    for (int y = 0; y < h_; y++) memset(lev + y * st, 0, w * sizeof(i16));
    u8 A[AS * AS]; memset(A, 0, AS * (h_ + 3));
    u8 cgf[9][9] = {};
    double k = ln / 1024, tailD = 0, bestDiff = 1e30, total = 0;
    int bestLast = -1, ngt = 0;
    u32 lbx[10], lby[10];
    auto lastBits = [&](u32* o, const Ctx* x, int l) {
      int mxg = kLastG[(1 << l) - 1]; u32 s = 0;
      for (int g = 0; g <= mxg; g++) { o[g] = s + (g < mxg ? binCost(x[g], 0) : 0) + (g < 4 ? 0 : ((g >> 1) - 1) * 1024); if (g < mxg) s += binCost(x[g], 1); }
    };
    lastBits(lbx, t.last[pc][0][lw - 2], lw); lastBits(lby, t.last[pc][1][lh - 2], lh);
    for (int i = last + 1; i < n; i++) { float v = a[(sc[i] >> 8) * w + (sc[i] & 255)]; tailD += v * v; }
    total = 0;
    for (int g = last >> 4; g >= 0; g--) {
      int gx = (sc[g << 4] & 255) >> 2, gy = (sc[g << 4] >> 8) >> 2, nb = cgf[gy][gx + 1] + cgf[gy + 1][gx];
      int hi = std::min(last, (g << 4) + 15);
      double J = 0, D0 = 0; int nz = 0, ngt0 = ngt;
      double sBest = bestDiff; int sLast = bestLast; double sTailD = tailD;
      for (int i = hi; i >= g << 4; i--) {
        int x = sc[i] & 255, y = sc[i] >> 8;
        float v = a[y * w + x]; double d0 = v * v;
        D0 += d0;
        int m = (int)(v + 0.5f);
        CoefCtx cc = coefCtx(A, x, y);
        const Ctx& sg = t.sigA[0][pc][cc.db][cc.sA];
        double best = d0 + k * binCost(sg, 0); int bl = 0; double noSig = 0;
        if (m) {
          int sb = kSb[std::min(cc.s, 15)], kk = riceK(cc.s);
          const Ctx &g1 = t.gtA[0][pc][cc.db][sb], &g2 = t.gtA[1][pc][cc.db][sb];
          double s1 = k * binCost(sg, 1);
          for (int l = m; l >= std::max(1, m - 1); l--) {
            u32 r = 1024;
            if (l == 1) r += binCost(g1, 0);
            else { r += binCost(g1, 1); if (l == 2) r += binCost(g2, 0); else {
              r += binCost(g2, 1); int e = l - 3, pq = e >> kk;
              if (pq < 10) { for (int z = 0; z < pq; z++) r += binCost(t.esc[kk][z], 1); r += binCost(t.esc[kk][pq], 0) + kk * 1024; }
              else { for (int z = 0; z < 10; z++) r += binCost(t.esc[kk][z], 1); r += 1024 * (2 * ilog2(((e - (10 << kk)) >> (kk + 1)) + 1) + 1 + kk + 1); }
            } }
            double cst = (v - l) * (v - l) + k * r;
            if (cst + s1 < best) { best = cst + s1; bl = l; noSig = cst; }
          }
        }
        if (bl) {
          nz++; if (bl > 1) ngt++;
          A[y * AS + x] = (u8)std::min(bl, 60);
          lev[y * st + x] = (i16)(c[y * w + x] < 0 ? -2 * bl : 2 * bl);
          double diff = tailD - (total + J) + (noSig - best) + k * (lbx[kLastG[x]] + lby[kLastG[y]]);
          if (diff < bestDiff) { bestDiff = diff; bestLast = i; }
        }
        J += best; tailD += d0;
      }
      if (g > 0) {
        double f0 = k * binCost(t.cg[pc][nb], 0), f1 = k * binCost(t.cg[pc][nb], 1);
        if (!nz || (D0 + f0 < J + f1 && g != last >> 4)) {
          if (nz) {
            for (int i = hi; i >= g << 4; i--) { int x = sc[i] & 255, y = sc[i] >> 8; A[y * AS + x] = 0; lev[y * st + x] = 0; }
            ngt = ngt0; bestDiff = sBest; bestLast = sLast; tailD = sTailD + D0;
          }
          total += D0 + f0;
        } else { cgf[gy][gx] = 1; total += J + f1; }
      } else total += J;
    }
    if (bestLast < 0) return 1e30;
    for (int i = last; i > bestLast; i--) lev[(sc[i] >> 8) * st + (sc[i] & 255)] = 0;
    return total + bestDiff;
  }
  // Trellis-coded quantisation: Viterbi search over the 4-state machine, with exact context modelling per path.
  double trellis(const float* c, int lw, int lh, int pl, double ln, float iv, i16* lev, int st, double& zeroCost) {
    const u16* sc = X.scan[lw - 2][lh - 2];
    int w = 1 << lw, h_ = 1 << lh, n = w * h_, pc = pl > 0;
    alignas(32) float a[1024];
    float mx = 0, e2 = 0;
    for (int i = 0; i < n; i++) { float v = std::fabs(c[i]) * iv; a[i] = v; mx = std::max(mx, v); e2 += v * v; }
    zeroCost = e2;
    if (mx < 0.6f) return 1e30;
    int last = n - 1;
    while (a[(sc[last] >> 8) * w + (sc[last] & 255)] < 0.6f) last--;
    const float k = (float)(ln / 1024);
    u32 lbx[10], lby[10];
    auto lastBits = [&](u32* o, const Ctx* x, int l) {
      int mxg = kLastG[(1 << l) - 1]; u32 s = 0;
      for (int g = 0; g <= mxg; g++) { o[g] = s + (g < mxg ? binCost(x[g], 0) : 0) + (g < 4 ? 0 : ((g >> 1) - 1) * 1024); if (g < mxg) s += binCost(x[g], 1); }
    };
    lastBits(lbx, t.last[pc][0][lw - 2], lw); lastBits(lby, t.last[pc][1][lh - 2], lh);
    // level cost table: [db][sum bucket][level 1..3+], first part only
    u32 gt[3][7][3];
    for (int d = 0; d < 3; d++) for (int s = 0; s < 7; s++) {
      const Ctx &g1 = t.gtA[0][pc][d][s], &g2 = t.gtA[1][pc][d][s];
      gt[d][s][0] = 1024 + binCost(g1, 0); gt[d][s][1] = 1024 + binCost(g1, 1) + binCost(g2, 0); gt[d][s][2] = 1024 + binCost(g1, 1) + binCost(g2, 1);
    }
    auto esc = [&](int e, int s) {
      int kk = riceK(s), pq = e >> kk; u32 r = 0;
      if (pq < 10) { for (int z = 0; z < pq; z++) r += binCost(t.esc[kk][z], 1); return r + binCost(t.esc[kk][pq], 0) + kk * 1024; }
      for (int z = 0; z < 10; z++) r += binCost(t.esc[kk][z], 1);
      return r + 1024 * (2 * ilog2(((e - (10 << kk)) >> (kk + 1)) + 1) + 1 + kk + 1);
    };
    struct Path { float J; i8 org; u8 seen, fresh; alignas(8) u8 L[8][8]; };  // org: which base array the path grew from
    struct Base { u8 A[AS * AS]; u8 cgf[9][9]; };
    static thread_local Base bb[2][4];
    static thread_local struct { i8 prev; i16 k; } dec[1024][4];
    static thread_local bool skipCg[64][4];
    int bi = 0;
    for (auto& b : bb[0]) { memset(b.A, 0, AS * (h_ + 3)); memset(b.cgf, 0, sizeof b.cgf); }
    float tail = 0;  // distortion of everything before the first coded coefficient
    for (int i = last + 1; i < n; i++) { float v = a[(sc[i] >> 8) * w + (sc[i] & 255)]; tail += v * v; }
    const float INF = 1e30f;
    Path P[4], N[4];
    for (auto& p : P) { p.J = INF; p.org = 0; p.seen = 0; p.fresh = 0; memset(p.L, 0, 64); }
    for (int g = last >> 4; g >= 0; g--) {
      int gx = (sc[g << 4] & 255) >> 2, gy = (sc[g << 4] >> 8) >> 2, hi = std::min(last, (g << 4) + 15);
      Base* B = bb[bi];
      float J0[4], D0 = 0; bool any = false;
      float cg0[4];
      for (int s = 0; s < 4; s++) {
        J0[s] = P[s].J; P[s].org = s; P[s].seen = 0; P[s].fresh = 0; memset(P[s].L, 0, 64); skipCg[g][s] = false; cg0[s] = 0;
        if (P[s].J < INF) { any = true; if (g > 0) { int nb = B[s].cgf[gy][gx + 1] + B[s].cgf[gy + 1][gx]; cg0[s] = k * binCost(t.cg[pc][nb], 0); P[s].J += k * binCost(t.cg[pc][nb], 1); } }
      }
      // cheap exit: a group with nothing near a reconstruction point stays empty
      float gm = 0; for (int i = hi; i >= g << 4; i--) { float v = a[(sc[i] >> 8) * w + (sc[i] & 255)]; D0 += v * v; gm = std::max(gm, v); }
      if (gm < 0.6f && g > 0) {
        for (int s = 0; s < 4; s++) if (J0[s] < INF) { P[s].J = J0[s] + D0 + cg0[s]; skipCg[g][s] = true; }
        tail += D0; continue;
      }
      // contribution of already finished groups to every context in this one
      u8 oS[4][16];
      if (any) for (int s = 0; s < 4; s++) if (J0[s] < INF)
        for (int q = 0; q < 16; q++) {
          const u8* A = B[s].A + (gy * 4 + (q >> 2)) * AS + gx * 4 + (q & 3);
          int r = A[1], d = A[AS], sm = r + A[2] + d + A[2 * AS] + A[AS + 1];
          oS[s][q] = std::min(sm, 200);
        }
      for (int i = hi; i >= g << 4; i--) {
        int x = sc[i] & 255, y = sc[i] >> 8, lx = x & 3, ly = y & 3, q = ly * 4 + lx, dg = x + y, db = dg < 2 ? 0 : dg < 5 ? 1 : 2;
        float v = a[y * w + x], d0 = v * v;
        for (auto& p : N) p.J = INF;
        i8 from[4] = {-2, -2, -2, -2}; i16 kv[4] = {0, 0, 0, 0};
        auto offer = [&](int ns, float J, int s, int lv) { if (J < N[ns].J) { N[ns].J = J; from[ns] = s; kv[ns] = lv; } };
        // nearest level of each parity for even (Q0) and odd (Q1) grids
        int e0 = (int)(v * 0.5f + 0.5f), e1 = (int)(v * 0.5f + 1.0f);
        for (int s = 0; s < 4; s++) {
          if (P[s].J >= INF) continue;
          const u8* A = &P[s].L[ly][lx];
          int sum = std::min(200, oS[(int)P[s].org][q] * !P[s].fresh + A[1] + A[2] + A[8] + A[16] + A[9]);
          int sb = kSb[std::min(sum, 15)];
          const Ctx& sg = t.sigA[kSigSet[s]][pc][db][std::min(sum, 7)];
          bool inf = g > 0 && !P[s].seen && !P[s].fresh && i == g << 4;
          float s1 = inf ? 0 : k * binCost(sg, 1);
          if (!inf) offer(kNext[s][0], P[s].J + d0 + k * binCost(sg, 0), s, 0);
          int odd = s >> 1, c0 = odd ? e1 : e0;
          float base = P[s].J + s1;
          int other = (2 * c0 - odd) > v ? c0 - 1 : c0 + 1;
          for (int z = 0; z < 2; z++) {
            int l = z ? other : c0; if (l < 1) continue;
            float df = v - (2 * l - odd);
            u32 r = gt[db][sb][std::min(l, 3) - 1]; if (l > 2) r += esc(l - 3, sum);
            offer(kNext[s][l & 1], base + df * df + k * r, s, l);
          }
        }
        if (e0 >= 1 || v > 0.6f) {  // start the block here
          float bs = tail + k * (lbx[kLastG[x]] + lby[kLastG[y]]);
          int c0 = std::max(e0, 1);
          for (int l = c0; l >= std::max(1, c0 - 1); l--) { float df = v - 2 * l; u32 r = gt[db][0][std::min(l, 3) - 1]; if (l > 2) r += esc(l - 3, 0); offer(kNext[0][l & 1], bs + df * df + k * r, -1, l); }
        }
        tail += d0;
        for (int s = 0; s < 4; s++) {
          dec[i][s].prev = from[s]; dec[i][s].k = kv[s];
          if (from[s] == -2) continue;
          if (from[s] >= 0) { const Path& o = P[(int)from[s]]; memcpy(N[s].L, o.L, 64); N[s].org = o.org; N[s].seen = o.seen | (kv[s] > 0); N[s].fresh = o.fresh; }
          else { memset(N[s].L, 0, 64); N[s].org = 0; N[s].seen = 1; N[s].fresh = 1; }
          N[s].L[ly][lx] = (u8)std::min<int>(kv[s], 60);
        }
        for (int s = 0; s < 4; s++) if (from[s] == -2) N[s].J = INF;
        memcpy(P, N, sizeof P);
      }
      // close the group: maybe drop it, then fold the local levels into the base arrays
      Base* M = bb[bi ^ 1];
      for (int s = 0; s < 4; s++) {
        bool sk = g > 0 && J0[s] < INF && J0[s] + D0 + cg0[s] < P[s].J;
        if (sk) { P[s].J = J0[s] + D0 + cg0[s]; skipCg[g][s] = true; }
        if (P[s].J >= INF) continue;
        if (!sk && P[s].fresh) { memset(M[s].A, 0, AS * (h_ + 3)); memset(M[s].cgf, 0, sizeof M[s].cgf); }
        else { const Base& o = B[sk ? s : (int)P[s].org]; memcpy(M[s].A, o.A, AS * (h_ + 3)); memcpy(M[s].cgf, o.cgf, sizeof o.cgf); }
        if (!sk) { for (int j = 0; j < 4; j++) memcpy(M[s].A + (gy * 4 + j) * AS + gx * 4, P[s].L[j], 4); M[s].cgf[gy][gx] = 1; }
      }
      bi ^= 1;
    }
    int bs = 0; for (int s = 1; s < 4; s++) if (P[s].J < P[bs].J) bs = s;
    if (P[bs].J >= INF) return 1e30;
    for (int y = 0; y < h_; y++) memset(lev + y * st, 0, w * sizeof(i16));
    double J = P[bs].J;
    static const u8 kStateOdd[4] = {0, 0, 1, 1};
    for (int g = 0, s = bs; g <= last >> 4; g++) {
      if (skipCg[g][s]) continue;
      for (int i = g << 4; i < (g << 4) + 16; i++) {
        int p = dec[i][s].prev, l = dec[i][s].k, x = sc[i] & 255, y = sc[i] >> 8;
        if (l) { int r = 2 * l - (p >= 0 ? kStateOdd[p] : 0); lev[y * st + x] = (i16)(c[y * w + x] < 0 ? -r : r); }
        if (p < 0) return J;
        s = p;
      }
    }
    return J;
  }
  double quant(const float* c, int lw, int lh, int pl, double ln, float ivHalf, i16* lev, int st, double& z) {
    if (!h.tq) return rdoq(c, lw, lh, pl, ln, ivHalf, lev, st, z);
    double J = trellis(c, lw, lh, pl, ln * 4, ivHalf * 2, lev, st, z);  // units of half steps
    z *= 0.25; return J > 1e29 ? J : J * 0.25;
  }
  // Transform + quantise one block, choosing the transform type. Returns RD cost (pixels^2 + lam*bits), sets cbf.
  double tu(const i16* r, int rs, int lw, int lh, int pl, int in, Ctx& cbfC, i16* lev, int ls, u8* txo, bool& cbf, int maxTx) {
    alignas(32) float c[1024];
    alignas(32) i16 tmp[1024];
    double s2 = (double)step[pl ? 1 : 0] * step[pl ? 1 : 0] * (pl ? wc : 1), ln = lam / s2;
    int w = 1 << lw, h_ = 1 << lh;
    double z = 0, best;
    cbf = false;
    { int64_t en = 0; for (int y = 0; y < h_; y++) { int s = 0; for (int x = 0; x < w; x++) s += r[y * rs + x] * r[y * rs + x]; en += s; }
      if (en * (double)inv[pl ? 1 : 0] * inv[pl ? 1 : 0] < 0.09) { if (txo) *txo = 0; return en * (pl ? wc : 1) + lam * bits(binCost(cbfC, 0)); } }  // no coefficient can survive
    fwdTx(r, rs, lw, lh, 0, c);
    bool hasTx = !pl && lw <= 4 && lh <= 4;
    double J = quant(c, lw, lh, pl, ln, inv[pl ? 1 : 0], lev, ls, z);
    double zc = z + ln * bits(binCost(cbfC, 0)), b1 = ln * bits(binCost(cbfC, 1));
    Ctx* k = hasTx ? t.tx[in][lw + lh - 4] : nullptr;
    best = J + b1 + (hasTx ? ln * bits(binCost(k[0], 0)) : 0);
    if (txo) *txo = 0;
    if (best < zc) cbf = true; else best = zc;
    if (hasTx && maxTx > 0 && (cbf || J < 1e29 || z > 4)) {
      for (int tx = 1; tx <= maxTx; tx++) {
        double zz;
        fwdTx(r, rs, lw, lh, tx, c);
        double j2 = quant(c, lw, lh, pl, ln, inv[0], tmp, w, zz);
        u32 b = binCost(k[0], 1) + binCost(k[1], tx == 1);
        if (tx > 1) b += binCost(k[2], tx == 2) + (tx > 2 ? 1024 : 0);
        j2 += b1 + ln * bits(b);
        if (j2 < best) {
          best = j2; cbf = true; *txo = tx;
          for (int y = 0; y < h_; y++) memcpy(lev + y * ls, tmp + y * w, w * sizeof(i16));
        }
      }
    }
    return best * s2;
  }

  // ------------------------------------------------------------ inter
  void residual(const i16* o, int os, const u8* p, int ps, i16* r, int rs, int w, int h_) {
    for (int y = 0; y < h_; y++) for (int x = 0; x < w; x++) r[y * rs + x] = o[y * os + x] - p[y * ps + x];
  }
  // Full RD cost of an inter CU whose motion is already set in T.u; decides residual, split, skip.
  void evalInter(Trial& T_) {
    CU& u = T_.u;
    alignas(32) u8 py[64 * 64], pc[2][32 * 32];
    alignas(32) i16 ry[64 * 64], rc[32 * 32];
    int w = 1 << u.lw, h_ = 1 << u.lh;
    predInter(fc.refs, u.m, u.x, u.y, w, h_, py, 64, pc[0], pc[1], 32);
    residual(oy, 64, py, 64, ry, 64, w, h_);
    double zd = 0;
    for (int y = 0; y < h_; y++) { int s = 0; for (int x = 0; x < w; x++) s += ry[y * 64 + x] * ry[y * 64 + x]; zd += s; }
    double zc[2];
    u.cbf = 0; u.tuSplit = 0; u.skip = 0; u.intra = 0; u.qp = curQp;
    u32 hb = hdrBits(u);
    double Jr = 0; int cbf = 0;
    double Jy = 0; int cy1 = 0;
    bool forced = u.lw == 6 || u.lh == 6;
    int mt = sp == 0 ? 4 : 1;
    forTU(u, [&](int i, int x, int y, int lw, int lh) {
      bool cb_; int off = (y - u.y) * 64 + x - u.x;
      Jy += tu(ry + off, 64, lw, lh, 0, 1, t.cbfY[1][forced ? 1 : 0], T_.cy + off, 64, &u.tx[i], cb_, mt);
      cy1 |= cb_ << i;
    });
    if (!forced) {
      Jy += lam * bits(binCost(t.tuSplit[2 + (u.lw + u.lh > 8)], 0));
      if (cy1 && (sp < 2 || u.lw + u.lh >= 9)) {
        CU v = u; v.tuSplit = 1;
        alignas(32) static thread_local i16 lv[64 * 64];
        double J2 = lam * bits(binCost(t.tuSplit[2 + (u.lw + u.lh > 8)], 1)); int c2 = 0;
        forTU(v, [&](int i, int x, int y, int lw, int lh) {
          bool cb_; int off = (y - u.y) * 64 + x - u.x;
          if (J2 > Jy) return;
          J2 += tu(ry + off, 64, lw, lh, 0, 1, t.cbfY[1][1], lv + off, 64, &v.tx[i], cb_, mt);
          c2 |= cb_ << i;
        });
        if (J2 < Jy && c2) {
          Jy = J2; cy1 = c2; u.tuSplit = 1; memcpy(u.tx, v.tx, 4);
          for (int y = 0; y < h_; y++) memcpy(T_.cy + y * 64, lv + y * 64, w * sizeof(i16));
        }
      }
    }
    Jr = Jy; cbf = cy1;
    for (int p = 0; p < 2; p++) {
      residual(oc[p], 32, pc[p], 32, rc, 32, w / 2, h_ / 2);
      double z = 0; for (int y = 0; y < h_ / 2; y++) for (int x = 0; x < w / 2; x++) z += rc[y * 32 + x] * rc[y * 32 + x];
      zc[p] = z * wc; zd += zc[p];
      bool cb_;
      Jr += tu(rc, 32, u.lw - 1, u.lh - 1, p + 1, 1, t.cbfC[p][p ? (cbf >> 4) & 1 : 1], p ? T_.cr : T_.cb, 32, nullptr, cb_, 0);
      cbf |= cb_ << (4 + p);
    }
    Jr += lam * bits(hb + binCost(t.rootCbf, 1));
    double Jz;
    if (u.merge) { u.skip = 1; Jz = zd + lam * bits(hdrBits(u)); u.skip = 0; }
    else Jz = zd + lam * bits(hb + binCost(t.rootCbf, 0));
    if (cbf && Jr < Jz) { T_.J = Jr; u.cbf = cbf; }
    else { T_.J = Jz; u.cbf = 0; u.tuSplit = 0; u.skip = u.merge; }
  }
  u32 mvBits(Mv a, Mv p) const {
    int dx = std::abs(a.x - p.x), dy = std::abs(a.y - p.y);
    return mvCost[0][dx ? ilog2(dx) + 1 : 0] + mvCost[1][dy ? ilog2(dy) + 1 : 0];
  }
  void initMvCost() {
    for (int k = 0; k < 2; k++) {
      u32 s = 0;
      for (int n = 0; n <= 16; n++) {
        mvCost[k][n] = s + (n < 15 ? binCost(t.mvdC[k][n], 0) : 0) + (n ? 1024 : 0) + (n > 1 ? (n - 1) * 1024 : 0);
        if (n < 15) s += binCost(t.mvdC[k][n], 1);
      }
    }
  }
  const u8* refPtr(const Frame& r, int x, int y, Mv m) const {
    int i = (m.y & 3) * 4 + (m.x & 3);
    const u8* b = i ? r.sub[i].data() + PAD * r.pl[0].st + PAD : r.pl[0].p;
    return b + (y + (m.y >> 2)) * r.pl[0].st + x + (m.x >> 2);
  }
  Mv clampS(int x, int y, Mv m) const {
    m.x = clip3((-72 - x) * 4, (f.w + 8 - x) * 4, m.x); m.y = clip3((-72 - y) * 4, (f.h + 8 - y) * 4, m.y); return m;
  }
  bool inR(int x, int y, Mv m) const { return m.x >= (-72 - x) * 4 && m.x <= (f.w + 8 - x) * 4 && m.y >= (-72 - y) * 4 && m.y <= (f.h + 8 - y) * 4; }
  static Mv mk(int x, int y) { Mv m; m.x = x; m.y = y; return m; }
  double subSearch(const i16* tg, const Frame& r, int x, int y, int w, int h_, Mv& mv, const Mv* mvp, double c, double scale, int s0, int s1, int iters) {
    int st = r.pl[0].st; double ls = lamS / 1024;
    auto cost = [&](Mv m) { return satd(tg, 64, refPtr(r, x, y, m), st, w, h_) * scale + ls * std::min(mvBits(m, mvp[0]), mvBits(m, mvp[1])); };
    if (c < 0) c = cost(mv);
    for (int s = s0; s >= s1; s >>= 1)
      for (int it = 0; it < iters; it++) {
        static const i8 d[8][2] = {{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
        Mv b = mv;
        for (int k = 0; k < (sp >= 2 ? 4 : 8); k++) {
          Mv m = mk(mv.x + d[k][0] * s, mv.y + d[k][1] * s);
          if (!inR(x, y, m)) continue;
          double v = cost(m); if (v < c) { c = v; b = m; }
        }
        if (b == mv) break;
        mv = b;
      }
    return c;
  }
  double motionSearch(int x, int y, int w, int h_, int l, int ri, const Mv* mvp, const Motion* mc, int nmc, Mv& out, Mv& sd) {
    const Frame& r = *fc.refs[l][ri];
    const u8* o = org.pl[0].p + y * org.pl[0].st + x;
    int os = org.pl[0].st, rs = r.pl[0].st;
    double ls = lamS / 1024;
    int sub = h_ >= 32 && sp >= 1 ? 2 : 1;
    auto cost = [&](Mv m) { return (double)sadBlk(o, os * sub, refPtr(r, x, y, m), rs * sub, w, h_ / sub) * sub + ls * std::min(mvBits(m, mvp[0]), mvBits(m, mvp[1])); };
    auto rd = [&](Mv m) { return clampS(x, y, mk((m.x + 2) & ~3, (m.y + 2) & ~3)); };
    Mv best = rd(mvp[0]); double bc = cost(best);
    auto tryM = [&](Mv m) { if (m == best || !inR(x, y, m)) return false; double v = cost(m); if (v < bc) { bc = v; best = m; return true; } return false; };
    tryM(rd(mvp[1])); tryM(mk(0, 0)); tryM(rd(sd));
    for (int i = 0; i < nmc; i++) if (mc[i].ref[l] == ri) tryM(rd(mc[i].mv[l]));
    Mv c0 = best;
    int far = 0, top = sp >= 2 ? 16 : sp == 1 ? 32 : 64;
    for (int s = 1; s <= top; s <<= 1) {
      int q_ = s * 4;
      static const i8 d[8][2] = {{0, -2}, {-2, 0}, {2, 0}, {0, 2}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
      bool hit = false;
      for (int k = 0; k < (s == 1 || (sp >= 2 && s < 8) ? 4 : 8); k++) hit |= tryM(mk(c0.x + d[k][0] * q_ / 2, c0.y + d[k][1] * q_ / 2));
      if (hit) far = s; else if (sp >= 1 && s >= 4 * std::max(far, 1)) break;
    }
    if (sp == 0 && w * h_ >= 256 && bc > w * h_ * 6) {  // hard block: coarse grid
      for (int j = -48; j <= 48; j += 8) for (int i = -64; i <= 64; i += 8) tryM(mk(c0.x + i * 4, c0.y + j * 4));
    }
    for (int it = 0; it < 24; it++) {
      Mv c1 = best; bool hit = false;
      static const i8 d[4][2] = {{0, -1}, {-1, 0}, {1, 0}, {0, 1}};
      if (it == 0 && far > 2) for (int s = far / 2; s > 1; s >>= 1) { Mv c2 = best; for (auto& e : d) tryM(mk(c2.x + e[0] * s * 4, c2.y + e[1] * s * 4)); }
      c1 = best;
      for (auto& e : d) hit |= tryM(mk(c1.x + e[0] * 4, c1.y + e[1] * 4));
      if (!hit) break;
    }
    sd = best;
    // sub-pel start: the unrounded predictors may already be better
    double c = -1; out = best;
    c = subSearch(oy, r, x, y, w, h_, out, mvp, -1, 1, 0, 1, 0);
    for (int i = 0; i < 2; i++) { Mv m = clampS(x, y, mvp[i]); if (m == out) continue; Mv z = m; double v = subSearch(oy, r, x, y, w, h_, z, mvp, -1, 1, 0, 1, 0); if (v < c) { c = v; out = m; } }
    return subSearch(oy, r, x, y, w, h_, out, mvp, c, 1, 2, 1, sp == 0 ? 3 : 2);
  }
  void setMvd(CU& u, const Mv mvp[2][MAXREF][2]) {
    for (int l = 0; l < 2; l++) {
      if (u.m.ref[l] < 0) { u.mvd[l] = Mv(); u.mvp[l] = 0; continue; }
      const Mv* p = mvp[l][(int)u.m.ref[l]];
      u.mvp[l] = mvBits(u.m.mv[l], p[1]) < mvBits(u.m.mv[l], p[0]);
      u.mvd[l] = mk(u.m.mv[l].x - p[u.mvp[l]].x, u.m.mv[l].y - p[u.mvp[l]].y);
    }
  }
  void take(Trial*& a, Trial*& b) { if (a->J < b->J) std::swap(a, b); }

  double tryInter(int x, int y, int lw, int lh, Trial*& A, Trial*& B, double& satdBest) {
    int w = 1 << lw, h_ = 1 << lh, dep = 6 - std::max(lw, lh);
    CU base; base.x = x; base.y = y; base.lw = lw; base.lh = lh; base.qp = curQp;
    Motion mc[NMERGE];
    int nm = buildMerge(fc, x, y, w, h_, mc);
    std::pair<double, int> mo[NMERGE];
    alignas(32) u8 p[64 * 64];
    double ls = lamS / 1024;
    u32 mb = 0;
    for (int i = 0; i < nm; i++) {
      predInter(fc.refs, mc[i], x, y, w, h_, p, 64, nullptr, nullptr, 0);
      u32 b = mb + (i < NMERGE - 1 ? binCost(t.mergeIdx[i], 0) : 0);
      if (i < NMERGE - 1) mb += binCost(t.mergeIdx[i], 1);
      mo[i] = {satd(oy, 64, p, 64, w, h_) + ls * b, i};
    }
    std::sort(mo, mo + nm);
    satdBest = mo[0].first;
    int K = sp == 0 ? 4 : sp == 1 ? 2 : 1;
    for (int i = 0; i < std::min(K, nm); i++) {
      if (i && mo[i].first > mo[0].first * 1.15 + lamS * 2) break;
      A->u = base; A->u.merge = 1; A->u.mergeIdx = mo[i].second; A->u.m = mc[mo[i].second];
      evalInter(*A); take(A, B);
    }
    if (sp >= 1 && B->u.skip && mo[0].first < w * h_ * (sp >= 2 ? 0.8 : 0.35) * std::sqrt(step[0])) return B->J;
    // explicit motion
    Mv mvp[2][MAXREF][2], mv[2][MAXREF]; double cs[2][MAXREF]; int br[2] = {0, 0};
    int nl = fc.sameLists ? 1 : 2;
    for (int l = 0; l < nl; l++) {
      double b = 1e30;
      for (int r = 0; r < f.nref[l]; r++) {
        cs[l][r] = 1e30;
        buildMvp(fc, x, y, w, h_, l, r, mvp[l][r]);
        if (sp >= 1 && r > 0 && std::min(lw, lh) <= 3 && sp >= 2) continue;
        cs[l][r] = motionSearch(x, y, w, h_, l, r, mvp[l][r], mc, nm, mv[l][r], seed[dep][l][r]) + lamS * (r + (nl == 2));
        if (cs[l][r] < b) { b = cs[l][r]; br[l] = r; }
      }
    }
    Motion m; double bc;
    if (nl == 1 || cs[0][br[0]] <= cs[1][br[1]]) { m.ref[0] = br[0]; m.mv[0] = mv[0][br[0]]; bc = cs[0][br[0]]; }
    else { m.ref[1] = br[1]; m.mv[1] = mv[1][br[1]]; bc = cs[1][br[1]]; }
    Motion uni = m; double uc = bc;
    // bi-prediction
    Motion bm; bool haveBi = true;
    if (nl == 2) { bm.ref[0] = br[0]; bm.ref[1] = br[1]; bm.mv[0] = mv[0][br[0]]; bm.mv[1] = mv[1][br[1]]; }
    else if (f.nref[0] > 1) {
      int r2 = -1; for (int r = 0; r < f.nref[0]; r++) if (r != br[0] && cs[0][r] < 1e29 && (r2 < 0 || cs[0][r] < cs[0][r2])) r2 = r;
      if (r2 < 0) haveBi = false;
      else { bm.ref[0] = br[0]; bm.ref[1] = r2; bm.mv[0] = mv[0][br[0]]; bm.mv[1] = mv[0][r2]; for (int r = 0; r < f.nref[0]; r++) memcpy((void*)mvp[1][r], (void*)mvp[0][r], sizeof mvp[1][r]), buildMvp(fc, x, y, w, h_, 1, r, mvp[1][r]); }
    } else haveBi = false;
    double bic = 1e30;
    if (haveBi) {
      alignas(32) i16 tg[64 * 64];
      int iters = sp == 0 ? 4 : 2;
      for (int it = 0; it < iters; it++) {
        int fix = it & 1 ? 0 : 1; if (nl == 2 && cs[0][br[0]] < cs[1][br[1]]) fix ^= 1;
        int o = 1 - fix, rf = bm.ref[fix], ro = bm.ref[o];
        const Frame& R = *fc.refs[fix][rf];
        Mv fm = clampS(x, y, bm.mv[fix]);
        const u8* s = refPtr(R, x, y, fm);
        for (int j = 0; j < h_; j++) for (int i = 0; i < w; i++) tg[j * 64 + i] = 2 * oy[j * 64 + i] - s[j * R.pl[0].st + i];
        Mv m1 = clampS(x, y, bm.mv[o]);
        double c = subSearch(tg, *fc.refs[o][ro], x, y, w, h_, m1, mvp[o][ro], -1, 0.5, it == 0 ? 4 : 2, 1, 2);
        c += ls * std::min(mvBits(fm, mvp[fix][rf][0]), mvBits(fm, mvp[fix][rf][1])) + lamS * (rf + ro + 1);
        bool same = m1 == bm.mv[o];
        if (c < bic) { bic = c; bm.mv[fix] = fm; bm.mv[o] = m1; } else break;
        if (same && it) break;
      }
      if (bic < bc) { m = bm; bc = bic; }
    }
    satdBest = std::min(satdBest, bc);
    if (sp >= 1 && bc > mo[0].first * 1.1 + lamS * 4) return B->J;
    A->u = base; A->u.m = m; setMvd(A->u, mvp); evalInter(*A); take(A, B);
    if ((sp == 0) && haveBi && std::max(uc, bic) < 1.25 * std::min(uc, bic)) {
      A->u = base; A->u.m = bic < uc ? uni : bm; setMvd(A->u, mvp); evalInter(*A); take(A, B);
    }
    return B->J;
  }

  // ------------------------------------------------------------ intra
  void tryIntra(int x, int y, int lw, int lh, Trial*& A, Trial*& B) {
    int w = 1 << lw, h_ = 1 << lh;
    CU& u = A->u;
    u = CU(); u.x = x; u.y = y; u.lw = lw; u.lh = lh; u.intra = 1; u.qp = curQp;
    Plane& Y = f.pl[0];
    alignas(32) u8 p[64 * 64];
    alignas(32) i16 r[64 * 64];
    double ls = lamS / 1024;
    double cost[35]; for (auto& c : cost) c = 1e30;
    auto eval = [&](int m) {
      if (m < 0 || m > 34 || cost[m] < 1e29) return;
      predIntra(f, u, 0, x, y, lw, lh, m, p, 64);
      u.mode[0] = u.mode[1] = u.mode[2] = u.mode[3] = m;
      cost[m] = satd(oy, 64, p, 64, w, h_) + ls * modeBits(u);
    };
    int stp = 4;
    eval(0); eval(1);
    for (int m = 2; m <= 34; m += stp) eval(m);
    auto bestM = [&] { return (int)(std::min_element(cost + 2, cost + 35) - cost); };
    int m0 = bestM(); eval(m0 - 2); eval(m0 + 2); m0 = bestM(); eval(m0 - 1); eval(m0 + 1);
    int ord[35]; for (int i = 0; i < 35; i++) ord[i] = i;
    std::sort(ord, ord + 35, [&](int a, int b) { return cost[a] < cost[b]; });
    int K = f.isI ? (sp == 0 ? 5 : sp == 1 ? 3 : 2) : (sp == 0 ? 3 : 1);
    double bj = 1e30; int bm = 0; u8 btx = 0; bool bcbf = false;
    alignas(32) i16 lv[64 * 64];
    int mt = sp == 0 ? 4 : 1;
    bool n8 = lw == 3 && lh == 3;
    for (int i = 0; i < K; i++) {
      if (i && cost[ord[i]] > cost[ord[0]] * 1.25) break;
      int m = ord[i];
      predIntra(f, u, 0, x, y, lw, lh, m, p, 64);
      residual(oy, 64, p, 64, r, 64, w, h_);
      bool cb_; u8 tx = 0;
      double j = tu(r, 64, lw, lh, 0, 0, t.cbfY[0][0], lv, 64, &tx, cb_, mt);
      u.mode[0] = u.mode[1] = u.mode[2] = u.mode[3] = m;
      j += lam * bits(modeBits(u) + binCost(n8 ? t.nxn : t.tuSplit[std::min((lw + lh - 6) >> 1, 1)], 0));
      if (j < bj) { bj = j; bm = m; btx = tx; bcbf = cb_; for (int k = 0; k < h_; k++) memcpy(A->cy + k * 64, lv + k * 64, w * sizeof(i16)); }
    }
    u.mode[0] = u.mode[1] = u.mode[2] = u.mode[3] = bm; u.tx[0] = btx; u.cbf = bcbf; u.tuSplit = 0;
    // split into four transform blocks (four separate directions for 8x8)
    if (sp < 2 || n8) {
      CU v = u; v.tuSplit = 1; v.cbf = 0;
      double j = lam * bits(binCost(n8 ? t.nxn : t.tuSplit[std::min((lw + lh - 6) >> 1, 1)], 1));
      if (!n8) j += lam * bits(modeBits(u));
      forTU(v, [&](int i, int tx, int ty, int tw, int th) {
        if (j >= bj) return;
        int off = (ty - y) * 64 + tx - x, W = 1 << tw, H = 1 << th;
        u8* d = Y.p + ty * Y.st + tx;
        double jb = 1e30; bool cb_ = false; u8 tb = 0; int mb = bm;
        int cand[8], nc = 0;
        if (n8) {
          double c4[8]; int all[8], na = 0;
          auto addc = [&](int m) { for (int k = 0; k < na; k++) if (all[k] == m) return; if (m >= 0 && m < 35 && na < 8) all[na++] = m; };
          addc(bm); for (int k = 0; k < 4; k++) addc(ord[k]); addc(0); addc(bm > 2 ? bm - 1 : 1); addc(bm > 1 && bm < 34 ? bm + 1 : 26);
          for (int k = 0; k < na; k++) { predIntra(f, v, 0, tx, ty, 2, 2, all[k], p, 64); c4[k] = satd4(oy + off, 64, p, 64) + (k ? lamS * 2 : 0); }
          for (int z = 0; z < (sp == 0 ? 3 : sp == 1 ? 2 : 1); z++) { int k = (int)(std::min_element(c4, c4 + na) - c4); if (c4[k] > 1e29) break; cand[nc++] = all[k]; c4[k] = 1e30; }
        } else cand[nc++] = bm;
        alignas(32) i16 l2[32 * 64];
        for (int z = 0; z < nc; z++) {
          predIntra(f, v, 0, tx, ty, tw, th, cand[z], p, 64);
          residual(oy + off, 64, p, 64, r, 64, W, H);
          bool c1; u8 t1 = 0;
          double jj = tu(r, 64, tw, th, 0, 0, t.cbfY[0][1], l2, 64, &t1, c1, mt);
          if (n8) {
            Est e; Syn<Est> s(e, t, fc, q0, h.qgLog); CU v2 = v; v2.mode[i] = cand[z]; s.lumaMode(v2, i); jj += lam * bits(e.n);
          }
          if (jj < jb) { jb = jj; cb_ = c1; tb = t1; mb = cand[z]; for (int k = 0; k < H; k++) memcpy(lv + off + k * 64, l2 + k * 64, W * sizeof(i16)); }
        }
        if (n8) v.mode[i] = mb;
        v.tx[i] = tb; v.cbf |= cb_ << i; j += jb;
        predIntra(f, v, 0, tx, ty, tw, th, n8 ? mb : bm, d, Y.st);
        if (cb_) addResidual(d, Y.st, lv + off, 64, tw, th, tb, curQp);
      });
      if (j < bj) { bj = j; u = v; for (int k = 0; k < h_; k++) memcpy(A->cy + k * 64, lv + k * 64, w * sizeof(i16)); }
    }
    double hdr = 0;
    if (!f.isI) hdr = lam * bits(binCost(t.skip[0], 0) + binCost(t.intra[0], 1));
    double J = bj + hdr;
    if (J >= B->J) return;
    // chroma needs the finished luma
    forTU(u, [&](int i, int tx, int ty, int tw, int th) {
      u8* d = Y.p + ty * Y.st + tx;
      predIntra(f, u, 0, tx, ty, tw, th, u.mode[n8 ? i : 0], d, Y.st);
      if ((u.cbf >> i) & 1) addResidual(d, Y.st, A->cy + (ty - y) * 64 + tx - x, 64, tw, th, u.tx[i], curQp);
    });
    double jc = 1e30; int bcm = 0, bcc = 0;
    alignas(32) i16 lc[2][32 * 32];
    std::pair<double, int> co[6];
    u32 pre = 0;
    alignas(32) static thread_local u8 pc[6][2][32 * 32];
    for (int cm = 0; cm < 6; cm++) {
      u.cmode = cm;
      double s = ls * (pre + (cm < 5 ? binCost(t.cm[cm], 0) : 0)); if (cm < 5) pre += binCost(t.cm[cm], 1);
      for (int k = 0; k < 2; k++) {
        if (cm == 0) predLM(f, u, k + 1, pc[cm][k], 32); else predIntra(f, u, k + 1, x >> 1, y >> 1, lw - 1, lh - 1, chromaMode(u), pc[cm][k], 32);
        if (lw > 3 && lh > 3) s += satd(oc[k], 32, pc[cm][k], 32, w / 2, h_ / 2);
        else for (int j = 0; j < h_ / 2; j += 4) for (int i = 0; i < w / 2; i += 4) s += satd4(oc[k] + j * 32 + i, 32, pc[cm][k] + j * 32 + i, 32);
      }
      co[cm] = {s, cm};
    }
    std::sort(co, co + 6);
    for (int z = 0; z < (sp == 0 ? 3 : sp == 1 ? 2 : 1); z++) {
      int cm = co[z].second, cc = 0; u.cmode = cm;
      u32 b = 0; for (int i = 0; i < 5; i++) { b += binCost(t.cm[i], i < cm); if (i >= cm) break; }
      double j = lam * bits(b);
      for (int k = 0; k < 2; k++) {
        residual(oc[k], 32, pc[cm][k], 32, r, 32, w / 2, h_ / 2);
        bool cb_; j += tu(r, 32, lw - 1, lh - 1, k + 1, 0, t.cbfC[k][k ? cc & 1 : 0], lc[k], 32, nullptr, cb_, 0);
        cc |= cb_ << k;
      }
      if (j < jc) { jc = j; bcm = cm; bcc = cc; memcpy(A->cb, lc[0], sizeof lc[0]); memcpy(A->cr, lc[1], sizeof lc[1]); }
    }
    u.cmode = bcm; u.cbf |= bcc << 4;
    A->J = J + jc;
    take(A, B);
  }
  u32 modeBits(CU& u) {
    Est e; Syn<Est> s(e, t, fc, q0, h.qgLog); int m = u.mode[0]; s.lumaMode(u, 0); u.mode[0] = m; return e.n;
  }

  // ------------------------------------------------------------ one CU: pick the best mode, leave it in the frame
  double cu(int x, int y, int lw, int lh) {
    setQp(qpAt(x, y, std::max(lw, lh)));
    int w = 1 << lw, h_ = 1 << lh;
    for (int j = 0; j < h_; j++) { const u8* s = org.pl[0].p + (y + j) * org.pl[0].st + x; for (int i = 0; i < w; i++) oy[j * 64 + i] = s[i]; }
    for (int p = 0; p < 2; p++) for (int j = 0; j < h_ / 2; j++) { const u8* s = org.pl[p + 1].p + (y / 2 + j) * org.pl[1].st + x / 2; for (int i = 0; i < w / 2; i++) oc[p][j * 32 + i] = s[i]; }
    Trial *A = tr[0].get(), *B = tr[1].get();
    A->J = B->J = 1e30;
    double sb = 1e30;
    if (!f.isI) tryInter(x, y, lw, lh, A, B, sb);
    if (lw < 6 && lh < 6 && (f.isI || sp == 0 || (B->u.cbf & 15))) { A->J = 1e30; tryIntra(x, y, lw, lh, A, B); }
    if (B->J > 1e29) return 1e30;
    CU& u = B->u;
    int ox = x & 63, oy_ = y & 63;
    if (u.cbf & 15) for (int j = 0; j < h_; j++) memcpy(cy + (oy_ + j) * 64 + ox, B->cy + j * 64, w * sizeof(i16));
    for (int p = 0; p < 2; p++) if ((u.cbf >> (4 + p)) & 1) for (int j = 0; j < h_ / 2; j++) memcpy((p ? cr : cb) + (oy_ / 2 + j) * 32 + ox / 2, (p ? B->cr : B->cb) + j * 32, w / 2 * sizeof(i16));
    // blocks whose own cbf bit is clear must hold zeros for the final pass
    forTU(u, [&](int i, int tx, int ty, int tw, int th) {
      if (!((u.cbf >> i) & 1)) { u.tx[i] = 0; for (int j = 0; j < 1 << th; j++) memset(cy + ((ty & 63) + j) * 64 + (tx & 63), 0, sizeof(i16) << tw); }
    });
    f.fill(u);
    reconCU(fc, u, cy, cb, cr);
    return B->J * wgt;
  }
  void save(Save& s, int x, int y, int ls) {
    int n = 1 << ls, ox = x & 63, o = y & 63, wv = std::min(n, f.w - x), hv = std::min(n, f.h - y);
    for (int j = 0; j < hv; j++) { memcpy(s.y + j * 64, f.pl[0].p + (y + j) * f.pl[0].st + x, wv); memcpy(s.cy + j * 64, cy + (o + j) * 64 + ox, n * 2); }
    for (int p = 0; p < 2; p++) for (int j = 0; j < hv / 2; j++) { memcpy(s.c[p] + j * 32, f.pl[p + 1].p + (y / 2 + j) * f.pl[1].st + x / 2, wv / 2); memcpy(s.cc[p] + j * 32, (p ? cr : cb) + (o / 2 + j) * 32 + ox / 2, n); }
    for (int j = 0; j < hv / 8; j++) memcpy((void*)(s.cu + j * 8), (void*)&f.at(x, y + j * 8), wv / 8 * sizeof(CU));
  }
  void load(Save& s, int x, int y, int ls) {
    int n = 1 << ls, ox = x & 63, o = y & 63, wv = std::min(n, f.w - x), hv = std::min(n, f.h - y);
    for (int j = 0; j < hv; j++) { memcpy(f.pl[0].p + (y + j) * f.pl[0].st + x, s.y + j * 64, wv); memcpy(cy + (o + j) * 64 + ox, s.cy + j * 64, n * 2); }
    for (int p = 0; p < 2; p++) for (int j = 0; j < hv / 2; j++) { memcpy(f.pl[p + 1].p + (y / 2 + j) * f.pl[1].st + x / 2, s.c[p] + j * 32, wv / 2); memcpy((p ? cr : cb) + (o / 2 + j) * 32 + ox / 2, s.cc[p] + j * 32, n); }
    for (int j = 0; j < hv / 8; j++) memcpy((void*)&f.at(x, y + j * 8), (void*)(s.cu + j * 8), wv / 8 * sizeof(CU));
  }
  double partBits(int x, int y, int ls, int v) { Est e; Syn<Est> s(e, t, fc, q0, h.qgLog); s.partition(x, y, ls, v); return lamF * bits(e.n); }

  double node(int x, int y, int ls) {
    if (x >= f.w || y >= f.h) return 0;
    int n = 1 << ls, hs = n / 2, d = 6 - ls;
    bool cx = x + n > f.w, cy_ = y + n > f.h;
    if (ls == 3) return cu(x, y, 3, 3);
    double best = 1e30; bool saved = false;
    auto keep = [&](double J) { if (J < best) { best = J; save(*sv[d], x, y, ls); saved = true; return true; } return false; };
    double pb[4]; for (int v = 0; v < 4; v++) pb[v] = partBits(x, y, ls, v);
    if (d > 0) memcpy((void*)seed[d], (void*)seed[d - 1], sizeof seed[d]);
    bool allowH = true, allowV = true;
    if (!cx && !cy_) {
      double J = cu(x, y, ls, ls);
      if (J < 1e29) keep(J + pb[0]);
      CU& u = f.at(x, y);
      if (J < 1e29 && u.skip && sp >= 1) { if (sp >= 2 || best < n * n * step[0] * step[0] * (ls == 4 ? 0.02 : 0.005)) return best; }
      if (sp >= 1 && u.cbf == 0 && ls <= 4 && !f.isI) allowH = allowV = false;
      if (ls == 6 && sp >= 1) allowH = allowV = false;
      if (sp >= 2) allowH = allowV = false;
      if (ls == 6 && f.isI) allowH = allowV = false;
    } else {
      allowH = cy_ && !cx && y + hs == f.h && !(f.isI && ls == 6); allowV = cx && !cy_ && x + hs == f.w && !(f.isI && ls == 6);
    }
    double jq = pb[1];
    for (int i = 0; i < 4 && jq < best; i++) jq += node(x + (i & 1) * hs, y + (i >> 1) * hs, ls - 1);
    keep(jq);
    if (allowH) {
      double j = pb[2] + cu(x, y, ls, ls - 1);
      if (j < best && !(cy_ && y + hs >= f.h)) j += cu(x, y + hs, ls, ls - 1);
      keep(j);
    }
    if (allowV) {
      double j = pb[3] + cu(x, y, ls - 1, ls);
      if (j < best && !(cx && x + hs >= f.w)) j += cu(x + hs, y, ls - 1, ls);
      keep(j);
    }
    if (saved) load(*sv[d], x, y, ls);
    return best;
  }
  // ------------------------------------------------------------ real coding pass
  void write(int x, int y, int ls) {
    if (x >= f.w || y >= f.h) return;
    if (ls >= h.qgLog) q.pending = true;
    const CU& u = f.at(x, y);
    int hs = 1 << (ls - 1), p;
    if (u.lw == ls && u.lh == ls) p = 0; else if (u.lw == ls) p = 2; else if (u.lh == ls) p = 3; else p = 1;
    Syn<Enc> s(ac, t, fc, q, h.qgLog, h.tq);
    s.partition(x, y, ls, p);
    auto leaf = [&](int X_, int Y_) { CU v = f.at(X_, Y_); s.pred(v); s.resi(v, cy, cb, cr); f.fill(v); };
    if (p == 0) leaf(x, y);
    else if (p == 1) for (int i = 0; i < 4; i++) write(x + (i & 1) * hs, y + (i >> 1) * hs, ls - 1);
    else if (p == 2) { leaf(x, y); if (y + hs < f.h) leaf(x, y + hs); }
    else { leaf(x, y); if (x + hs < f.w) leaf(x + hs, y); }
  }
  void run() {
    lam = 0; step[0] = 0; curQp = -1;
    memset(cy, 0, sizeof cy); memset(cb, 0, sizeof cb); memset(cr, 0, sizeof cr);
    memset((void*)seed, 0, sizeof seed);
    for (int y = 0; y < f.h; y += CTU) for (int x = 0; x < f.w; x += CTU) {
      initMvCost();
      node(x, y, 6);
      write(x, y, 6);
    }
  }
};

// ---------------------------------------------------------------- look-ahead
// Estimates, at half resolution, how much every 16x16 area will be reused by later pictures.
struct Look {
  Plane p; int bw = 0, bh = 0;
  std::vector<float> ic, pc, prop;          // intra cost, best cost, accumulated reuse
  std::vector<Mv> mv[2]; std::vector<u8> use;  // half-res full-pel motion, bit per reference used
  int ref[2] = {-1, -1}, done[2] = {-1, -1};
  JobP ready, job;
  void init(const Frame& s) {
    bw = (s.w + 15) >> 4; bh = (s.h + 15) >> 4;
    p.init(bw * 8, bh * 8);
    for (int y = 0; y < p.h; y++) {
      const u8* a = s.pl[0].p + std::min(2 * y, s.h - 2) * s.pl[0].st;
      for (int x = 0; x < p.w; x++) { int k = std::min(2 * x, s.w - 2); p.p[y * p.st + x] = (a[k] + a[k + 1] + a[k + s.pl[0].st] + a[k + s.pl[0].st + 1] + 2) >> 2; }
    }
    p.extend();
  }
  void analyse(const Look* r0, const Look* r1) {
    int n = bw * bh; ic.assign(n, 0); pc.assign(n, 0); use.assign(n, 0);
    for (auto& m : mv) m.assign(n, Mv());
    const Look* R[2] = {r0, r1};
    i16 o[64]; u8 b[64];
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
      int i = by * bw + bx; const u8* s = p.p + by * 8 * p.st + bx * 8;
      for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) o[y * 8 + x] = s[y * p.st + x];
      int c = 1 << 30, dc = 0;
      for (int k = 0; k < 8; k++) dc += s[k - p.st] + s[k * p.st - 1];
      memset(b, (dc + 8) >> 4, 64); c = std::min(c, satd(o, 8, b, 8, 8, 8));
      for (int k = 0; k < 8; k++) memcpy(b + k * 8, s - p.st, 8); c = std::min(c, satd(o, 8, b, 8, 8, 8));
      for (int k = 0; k < 8; k++) memset(b + k * 8, s[k * p.st - 1], 8); c = std::min(c, satd(o, 8, b, 8, 8, 8));
      for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) b[y * 8 + x] = ((7 - x) * s[y * p.st - 1] + (x + 1) * s[8 - p.st] + (7 - y) * s[x - p.st] + (y + 1) * s[8 * p.st - 1] + 8) >> 4;
      c = std::min(c, satd(o, 8, b, 8, 8, 8));
      ic[i] = c + 12; float best = ic[i];
      const u8* bp[2] = {nullptr, nullptr};
      for (int l = 0; l < 2; l++) {
        if (!R[l]) continue;
        const Plane& q = R[l]->p;
        auto ok = [&](int mx, int my) { return bx * 8 + mx >= -40 && by * 8 + my >= -40 && bx * 8 + mx <= p.w + 32 && by * 8 + my <= p.h + 32; };
        auto at = [&](int mx, int my) { return q.p + (by * 8 + my) * q.st + bx * 8 + mx; };
        int mx = 0, my = 0, bc = sadBlk(s, p.st, at(0, 0), q.st, 8, 8) - 8;
        auto tryM = [&](int x, int y) { if (!ok(x, y)) return false; int v = sadBlk(s, p.st, at(x, y), q.st, 8, 8); if (v < bc) { bc = v; mx = x; my = y; return true; } return false; };
        if (bx) tryM(mv[l][i - 1].x, mv[l][i - 1].y);
        if (by) { tryM(mv[l][i - bw].x, mv[l][i - bw].y); if (bx + 1 < bw) tryM(mv[l][i - bw + 1].x, mv[l][i - bw + 1].y); }
        if (bc > 64) { int cx = mx, cy = my; for (int d = 2; d <= 16; d *= 2) for (int k = 0; k < 8; k++) { static const i8 D[8][2] = {{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}}; tryM(cx + D[k][0] * d, cy + D[k][1] * d); } }
        for (int it = 0; it < 12; it++) { int cx = mx, cy = my; bool h = tryM(cx - 1, cy); h |= tryM(cx + 1, cy); h |= tryM(cx, cy - 1); h |= tryM(cx, cy + 1); if (!h) break; }
        mv[l][i].x = mx; mv[l][i].y = my; bp[l] = at(mx, my);
        float v = satd(o, 8, bp[l], q.st, 8, 8);
        // half-pel refinement by averaging neighbours
        for (int k = 0; k < 4; k++) { static const i8 D[4][2] = {{0, -1}, {-1, 0}, {1, 0}, {0, 1}}; const u8* t = bp[l] + D[k][1] * q.st + D[k][0]; for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) b[y * 8 + x] = (bp[l][y * q.st + x] + t[y * q.st + x] + 1) >> 1; v = std::min(v, (float)satd(o, 8, b, 8, 8, 8)); }
        v += 6;
        if (v < best) { best = v; use[i] = 1 << l; }
      }
      if (bp[0] && bp[1]) {
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) b[y * 8 + x] = (bp[0][y * R[0]->p.st + x] + bp[1][y * R[1]->p.st + x] + 1) >> 1;
        float v = satd(o, 8, b, 8, 8, 8) + 9; if (v < best) { best = v; use[i] = 3; }
      }
      pc[i] = best;
    }
  }
  void propagate(Look* r0, Look* r1) const {
    Look* R[2] = {r0, r1};
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
      int i = by * bw + bx; if (!use[i]) continue;
      float amt = (ic[i] + prop[i]) * (1 - pc[i] / ic[i]); if (use[i] == 3) amt *= 0.5f;
      for (int l = 0; l < 2; l++) if (((use[i] >> l) & 1) && R[l]) {
        int x = bx * 8 + mv[l][i].x, y = by * 8 + mv[l][i].y, cx = x >> 3, cy = y >> 3, fx = x & 7, fy = y & 7;
        for (int k = 0; k < 4; k++) { int X_ = cx + (k & 1), Y_ = cy + (k >> 1); if (X_ < 0 || Y_ < 0 || X_ >= bw || Y_ >= bh) continue; R[l]->prop[Y_ * bw + X_] += amt * ((k & 1) ? fx : 8 - fx) * ((k >> 1) ? fy : 8 - fy) / 64; }
      }
    }
  }
};
typedef std::shared_ptr<Look> LookP;

// Motion-compensated temporal noise reduction for pictures that many others are predicted from.
void temporalFilter(Frame& f, const std::vector<std::pair<FrameP, int>>& nb, int qp, double strength) {
  const int B = 8, bw = f.w / B, bh = f.h / B;
  Frame src = f; for (int c = 0; c < 3; c++) src.pl[c].p = src.pl[c].buf.data() + (f.pl[c].p - f.pl[c].buf.data());
  struct Ref { const Frame* r; std::vector<Mv> mv; std::vector<float> err; float s; };
  std::vector<Ref> R;
  static const float kS[4] = {0.85f, 0.57f, 0.41f, 0.33f}, kS2[4] = {1.13f, 0.97f, 0.81f, 0.57f};
  const Plane& P = src.pl[0]; int st = P.st;
  for (auto& n : nb) {
    Ref r; r.r = n.first.get(); r.mv.assign(bw * bh, Mv()); r.err.assign(bw * bh, 0);
    int far = clip3(0, 3, std::abs(n.second) - 1);
    r.s = nb.size() > 4 ? kS[far] : kS2[far];
    const Plane& Q = r.r->pl[0];
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
      int i = by * bw + bx, x = bx * B, y = by * B; const u8* s = P.p + y * st + x;
      // whole-pixel search on a 16x16 window centred on the block for stable motion
      int x0 = clip3(0, f.w - 16, x - 4), y0 = clip3(0, f.h - 16, y - 4); const u8* s16 = P.p + y0 * st + x0;
      auto ok = [&](int mx, int my) { return x + mx > -56 && y + my > -56 && x + mx < f.w + 40 && y + my < f.h + 40; };
      int mx = 0, my = 0, bc = sadBlk(s16, st, Q.p + y0 * Q.st + x0, Q.st, 16, 16);
      auto tryM = [&](int a, int b) { if (!ok(a, b)) return false; int v = sadBlk(s16, st, Q.p + (y0 + b) * Q.st + x0 + a, Q.st, 16, 16); if (v < bc) { bc = v; mx = a; my = b; return true; } return false; };
      if (bx) tryM((r.mv[i - 1].x + 2) >> 2, (r.mv[i - 1].y + 2) >> 2);
      if (by) { tryM((r.mv[i - bw].x + 2) >> 2, (r.mv[i - bw].y + 2) >> 2); if (bx + 1 < bw) tryM((r.mv[i - bw + 1].x + 2) >> 2, (r.mv[i - bw + 1].y + 2) >> 2); }
      static const i8 D[8][2] = {{0, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
      if (bc > 512) { int cx = mx, cy = my; for (int d = 2; d <= 16; d *= 2) for (auto& e : D) tryM(cx + e[0] * d, cy + e[1] * d); }
      for (int it = 0; it < 16; it++) { int cx = mx, cy = my; bool h = false; for (int k = 0; k < 4; k++) h |= tryM(cx + D[k][0], cy + D[k][1]); if (!h) break; }
      i16 t[16 * 16];
      auto cost = [&](Mv m) { mcLuma(Q, x0, y0, 16, 16, m, t, 16); int e = 0; for (int j = 0; j < 16; j++) for (int k = 0; k < 16; k++) e += std::abs(((t[j * 16 + k] + 32) >> 6) - s16[j * st + k]); return e; };
      Mv m; m.x = mx * 4; m.y = my * 4; int c = bc;
      for (int s1 = 2; s1; s1 >>= 1) { Mv b = m; for (auto& e : D) { Mv q; q.x = m.x + e[0] * s1; q.y = m.y + e[1] * s1; int v = cost(q); if (v < c) c = v, b = q; } m = b; }
      r.mv[i] = m;
      i16 u[64]; mcLuma(Q, x, y, 8, 8, m, u, 8); int e = 0; for (int j = 0; j < 8; j++) for (int k = 0; k < 8; k++) { int d = ((u[j * 8 + k] + 32) >> 6) - s[j * st + k]; e += d * d; }
      r.err[i] = e / 64.f;
    }
    R.push_back(std::move(r));
  }
  double q = std::max(0, qp - 10); float sg[2] = {(float)std::max(1.0, q * q * 9 / 16), 56.f};
  float lut[2][256]; for (int c = 0; c < 2; c++) for (int d = 0; d < 256; d++) lut[c][d] = (float)(strength * (c ? 0.55 : 0.4) * std::exp(-d * d / (2.0 * sg[c])));
  for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
    int i = by * bw + bx, x = bx * B, y = by * B;
    float me = 1e30f; for (auto& r : R) me = std::min(me, r.err[i]);
    float num[3][64], den[3][64];
    for (int c = 0; c < 3; c++) { int b = c ? 4 : 8; const Plane& S = src.pl[c]; for (int j = 0; j < b; j++) for (int k = 0; k < b; k++) { num[c][j * 8 + k] = S.p[(y >> (c > 0)) * S.st + j * S.st + (x >> (c > 0)) + k]; den[c][j * 8 + k] = 1; } }
    for (auto& r : R) {
      u8 p[3][64]; Frame* refs[2][MAXREF] = {}; refs[0][0] = const_cast<Frame*>(r.r); Motion m; m.ref[0] = 0; m.mv[0] = r.mv[i];
      predInter(refs, m, x, y, 8, 8, p[0], 8, p[1], p[2], 8);
      float ws = r.s * (r.err[i] < 50 ? 1.f : r.err[i] < 100 ? 0.8f : 0.6f) * (me > 0 ? (me + 1) / (r.err[i] + 1) : 1);
      for (int c = 0; c < 3; c++) { int b = c ? 4 : 8; const Plane& S = src.pl[c]; const u8* s = S.p + (y >> (c > 0)) * S.st + (x >> (c > 0)); for (int j = 0; j < b; j++) for (int k = 0; k < b; k++) { int v = p[c][j * 8 + k]; float w = ws * lut[c > 0][std::abs(v - s[j * S.st + k])]; num[c][j * 8 + k] += w * v; den[c][j * 8 + k] += w; } }
    }
    for (int c = 0; c < 3; c++) { int b = c ? 4 : 8; Plane& S = f.pl[c]; u8* d = S.p + (y >> (c > 0)) * S.st + (x >> (c > 0)); for (int j = 0; j < b; j++) for (int k = 0; k < b; k++) d[j * S.st + k] = clip8((int)(num[c][j * 8 + k] / den[c][j * 8 + k] + 0.5f)); }
  }
}

struct CtxSlot { std::shared_ptr<Ctxs> t; JobP job; };
struct Slot { FrameP f; JobP job; int poc = -1, layer = 0; };
}  // namespace

int encodeStream(const StreamHdr& sh, const EncCfg& cfg, std::function<ImageP()> read, std::function<void(const u8*, size_t)> write) {
  u8 hd[16] = {'L', 'A', 'R', 'K', 1, 0, (u8)sh.w, (u8)(sh.w >> 8), (u8)sh.h, (u8)(sh.h >> 8), (u8)sh.fpsN, (u8)(sh.fpsN >> 8), (u8)(sh.fpsN >> 16), (u8)sh.fpsD, (u8)(sh.fpsD >> 8), 0};
  write(hd, 16);
  int W = (sh.w + 7) & ~7, H = (sh.h + 7) & ~7;
  enum { kGop = 16 };
  std::map<int, FrameP> src;
  int nread = 0; bool eof = false;
  auto fetch = [&](int upto) {
    while (!eof && nread <= upto) {
      ImageP im = read();
      if (!im) { eof = true; break; }
      FrameP f = std::make_shared<Frame>(); f->init(W, H); f->poc = nread;
      const u8* s = im->d.data();
      for (int c = 0; c < 3; c++) {
        int w = c ? (sh.w + 1) / 2 : sh.w, h = c ? (sh.h + 1) / 2 : sh.h; Plane& P = f->pl[c];
        for (int y = 0; y < P.h; y++) { const u8* r = s + std::min(y, h - 1) * w; memcpy(P.p + y * P.st, r, w); memset(P.p + y * P.st + w, r[w - 1], P.w - w); }
        s += w * h;
      }
      for (auto& P : f->pl) P.extend();
      src[nread++] = f;
    }
  };
  struct Out { JobP job; std::shared_ptr<std::vector<u8>> d; FrameHdr h; std::shared_ptr<std::string> log; };
  std::deque<Out> outq;
  Slot slot[NSLOT]; CtxSlot cs[NCTXSLOT];
  Sched sched(std::max(1, cfg.threads));
  auto drain = [&](size_t keep) {
    while (outq.size() > keep) {
      Out o = outq.front(); outq.pop_front();
      sched.wait(o.job);
      u32 n = o.d->size(); u8 l[4] = {(u8)n, (u8)(n >> 8), (u8)(n >> 16), (u8)(n >> 24)};
      write(l, 4); write(o.d->data(), n);
      if (cfg.verbose) fputs(o.log->c_str(), stderr);
    }
  };
  // Tuning constants, chosen on the t_* clips only
  const double kKeyQp = -2, kLambda = 1.45, kReuse = 2.2, kBaseQp = 6, kLayerStep = 1.0, kDenoise = 1.95, kDenoiseMid = 1.17;
  std::map<int, LookP> look;
  const int LA = 3;  // look-ahead length in groups
  auto structure = [&](int a, int b, std::vector<int>& order) {  // coding order and references of one group
    look[b]->ref[0] = b / cfg.keyint != a / cfg.keyint ? -1 : a; look[b]->ref[1] = -1; order.push_back(b);
    std::vector<std::pair<int, int>> seg{{a, b}}, nx;
    while (!seg.empty()) { nx.clear(); for (auto& s : seg) if (s.second - s.first > 1) { int m = (s.first + s.second) / 2; look[m]->ref[0] = s.first; look[m]->ref[1] = s.second; order.push_back(m); nx.push_back({s.first, m}); nx.push_back({m, s.second}); } seg = nx; }
  };
  auto plan = [&](int base) {  // refresh reuse estimates for everything from `base` on
    int endAll = std::min(base + kGop * LA, nread - 1);
    for (int i = base; i <= endAll; i++) if (!look.count(i)) {
      LookP l = std::make_shared<Look>(); FrameP f = src[i]; look[i] = l;
      l->ready = std::make_shared<Job>(); l->ready->run = [l, f] { l->init(*f); }; sched.add(l->ready);
    }
    std::vector<int> order; order.push_back(base);
    for (int a = base; a < endAll; a = std::min(a + kGop, endAll)) structure(a, std::min(a + kGop, endAll), order);
    for (int i : order) { LookP l = look[i];
      if (l->job && i != base && (l->done[0] != l->ref[0] || l->done[1] != l->ref[1])) l->job = nullptr;  // the last group changed shape
      if (l->job) continue;
      LookP a = l->ref[0] >= 0 && look.count(l->ref[0]) ? look[l->ref[0]] : nullptr, b = l->ref[1] >= 0 ? look[l->ref[1]] : nullptr;
      if (i == base && base > 0) a = b = nullptr;
      l->done[0] = l->ref[0]; l->done[1] = l->ref[1];
      l->job = std::make_shared<Job>(); l->job->deps.push_back(l->ready); if (a) l->job->deps.push_back(a->ready); if (b) l->job->deps.push_back(b->ready);
      l->job->run = [l, a, b] { l->analyse(a.get(), b.get()); }; sched.add(l->job); }
    for (int i : order) { sched.wait(look[i]->job); look[i]->prop.assign(look[i]->ic.size(), 0); }
    for (size_t k = order.size() - 1; k > 0; k--) { Look* l = look[order[k]].get(); l->propagate(l->ref[0] >= 0 ? look[l->ref[0]].get() : nullptr, l->ref[1] >= 0 ? look[l->ref[1]].get() : nullptr); }
  };
  auto submit = [&](int poc, int layer, bool isI, int keepSlot, int save) {
    FrameHdr h; h.poc = poc; h.layer = layer; h.isI = isI;
    h.tq = isI; h.storeSlot = keepSlot; h.ctxSave = save; h.qgLog = 5;
    const Look& la = *look[poc];
    auto dq = std::make_shared<std::vector<float>>(la.ic.size());
    double mean = 0;
    for (size_t i = 0; i < la.ic.size(); i++) mean += (*dq)[i] = -kReuse * std::log2((la.ic[i] + la.prop[i]) / la.ic[i]);
    mean /= la.ic.size();
    double want = cfg.qp + kBaseQp + (isI ? kKeyQp : kLayerStep * layer) + mean;
    h.qp = clip3(1, 51, (int)std::floor(want + 0.5));
    for (auto& v : *dq) v += want - mean - h.qp;
    int cl = isI ? 7 : std::min(layer, 6);  // each layer keeps its own adapted models
    if (!isI && cs[cl].t) h.ctxLoad = cl;
    else if (!isI && layer > 0 && cs[layer - 1].t) h.ctxLoad = layer - 1;
    FrameP f = std::make_shared<Frame>(); f->poc = poc; f->isI = isI;
    JobP job = std::make_shared<Job>();
    auto fc = std::make_shared<FrameCtx>();
    std::vector<FrameP> hold;
    if (!isI) {
      std::vector<std::pair<int, int>> past, fut;
      for (int i = 0; i < NSLOT; i++) if (slot[i].f && slot[i].poc >= 0) { if (slot[i].poc < poc) past.push_back({poc - slot[i].poc, i}); else fut.push_back({slot[i].poc - poc, i}); }
      std::sort(past.begin(), past.end()); std::sort(fut.begin(), fut.end());
      std::vector<int> L[2];
      int nmax = cfg.speed == 0 || cfg.speed == 1 ? 3 : 2;
      if (fut.empty()) { nmax = cfg.speed == 0 || cfg.speed == 1 ? 4 : 3; }
      for (auto& p : past) if ((int)L[0].size() < nmax) L[0].push_back(p.second);
      for (auto& p : fut) if ((int)L[1].size() < std::min(nmax, 2)) L[1].push_back(p.second);
      if (L[1].empty()) L[1] = L[0];
      fc->sameLists = L[0] == L[1];
      for (int l = 0; l < 2; l++) {
        h.nref[l] = f->nref[l] = L[l].size();
        for (int i = 0; i < f->nref[l]; i++) { Slot& s = slot[L[l][i]]; h.refSlot[l][i] = L[l][i]; fc->refs[l][i] = s.f.get(); f->refPoc[l][i] = s.poc; hold.push_back(s.f); job->deps.push_back(s.job); }
      }
    }
    std::shared_ptr<Ctxs> in, out = std::make_shared<Ctxs>();
    if (h.ctxLoad != 255) { in = cs[h.ctxLoad].t; job->deps.push_back(cs[h.ctxLoad].job); }
    auto data = std::make_shared<std::vector<u8>>(); auto log = std::make_shared<std::string>();
    FrameP org = src[poc];
    enum { MR = 4 };
    std::vector<std::pair<FrameP, int>> nbr; double fs = layer == 0 ? kDenoise : layer == 1 ? kDenoiseMid : 0;
    if (fs > 0) for (int d = 1; d <= MR; d++) for (int s = -1; s <= 1; s += 2) if (src.count(poc + s * d)) nbr.push_back({src[poc + s * d], s * d});
    static const double kLam[7] = {0.40, 0.45, 0.50, 0.55, 0.62, 0.7, 0.7};
    double lm = (isI ? 0.40 : kLam[layer]) * kLambda;
    job->run = [=, &cfg] {
      f->init(W, H); fc->f = f.get();
      FrameP tgt = org;
      if (nbr.size() >= 1) { tgt = std::make_shared<Frame>(*org); for (int c = 0; c < 3; c++) tgt->pl[c].p = tgt->pl[c].buf.data() + (org->pl[c].p - org->pl[c].buf.data()); temporalFilter(*tgt, nbr, cfg.qp, fs); }
      *out = in ? *in : Ctxs(isI);
#ifdef LARK_TRAIN
      if (!in) *out = Ctxs();
#endif
      std::unique_ptr<FrameEnc> e(new FrameEnc(*fc, *tgt, h, cfg, *out, dq.get(), lm));
      e->run();
      deblock(*f);
#ifdef LARK_TRAIN  // used by tools/train.py
      { std::string nm = std::string(getenv("DUMP")) + (isI ? ".I." : ".B.") + std::to_string(poc); FILE* g = fopen(nm.c_str(), "wb"); fwrite(out.get(), sizeof(Ctxs), 1, g); fclose(g); }
#endif
      e->ac.flush();
      packHdr(*data, h); data->insert(data->end(), e->ac.out.begin(), e->ac.out.end());
      if (cfg.verbose) {
        double ps[3];
        for (int c = 0; c < 3; c++) { double s = 0; int w = c ? (sh.w + 1) / 2 : sh.w, hh = c ? (sh.h + 1) / 2 : sh.h; for (int y = 0; y < hh; y++) s += sse(f->pl[c].p + y * f->pl[c].st, f->pl[c].st, org->pl[c].p + y * org->pl[c].st, org->pl[c].st, w, 1); ps[c] = 10 * log10(255.0 * 255 * w * hh / std::max(s, 1.0)); }
        char b[160]; snprintf(b, sizeof b, "poc %4d %c layer %d qp %2d bytes %6zu psnr %.3f %.3f %.3f\n", h.poc, h.isI ? 'I' : 'B', h.layer, h.qp, data->size(), ps[0], ps[1], ps[2]); *log = b;
      }
      if (h.storeSlot != 255) { for (auto& P : f->pl) P.extend(); buildSub(*f); }
      (void)hold;
    };
    if (save != 255) { cs[save].t = out; cs[save].job = job; }
    if (keepSlot != 255) { slot[keepSlot].f = f; slot[keepSlot].job = job; slot[keepSlot].poc = poc; slot[keepSlot].layer = layer; }
    sched.add(job);
    outq.push_back({job, data, h, log});
    drain(40);
  };
  auto freeSlot = [&](int keepBases) {  // oldest non-base first, bases beyond the newest few
    for (int i = 0; i < NSLOT; i++) if (!slot[i].f) return i;
    int b = 0; for (int i = 1; i < NSLOT; i++) if (slot[i].poc < slot[b].poc) b = i;
    (void)keepBases; return b;
  };
  int last = -1;  // last base picture
  fetch(0);
  if (!nread) return 0;
  while (true) {
    if (last < 0) { fetch(kGop * LA); plan(0); submit(0, 0, true, freeSlot(0), 7); cs[0] = cs[7]; cs[0].t = nullptr; last = 0; }
    fetch(last + kGop * (LA + 1));
    int end = std::min(last + kGop, nread - 1);
    if (end <= last) break;
    // drop leftovers of the previous group, keep the newest three base pictures and the previous middle one
    std::vector<int> bases; for (int i = 0; i < NSLOT; i++) if (slot[i].f && slot[i].layer == 0) bases.push_back(slot[i].poc);
    std::sort(bases.rbegin(), bases.rend());
    for (int i = 0; i < NSLOT; i++) if (slot[i].f) { bool keep = slot[i].layer == 0 && (bases.size() <= 3 || slot[i].poc >= bases[2]); keep |= slot[i].layer == 1 && slot[i].poc > last - kGop; if (!keep) slot[i] = Slot(); }
    plan(last);
    bool intra = end / cfg.keyint != last / cfg.keyint;
    submit(end, 0, intra, freeSlot(3), intra ? 7 : 0);
    // breadth-first over the hierarchy so that every layer can run in parallel
    std::vector<std::pair<int, int>> seg{{last, end}};
    for (int layer = 1; !seg.empty(); layer++) {
      std::vector<std::pair<int, int>> nx; std::vector<int> mids;
      for (auto& s : seg) if (s.second - s.first > 1) { int m = (s.first + s.second) / 2; mids.push_back(m); nx.push_back({s.first, m}); nx.push_back({m, s.second}); }
      for (size_t i = 0; i < mids.size(); i++) {
        bool ref = false; for (auto& s : nx) if ((s.first == mids[i] || s.second == mids[i]) && s.second - s.first > 1) ref = true;
        submit(mids[i], layer, false, ref ? freeSlot(3) : 255, i + 1 == mids.size() ? layer : 255);
      }
      seg = nx;
    }
    for (auto it = src.begin(); it != src.end();) if (it->first < end - 4) it = src.erase(it); else ++it;
    for (auto it = look.begin(); it != look.end();) if (it->first < end) it = look.erase(it); else ++it;
    last = end;
  }
  drain(0);
  return nread;
}

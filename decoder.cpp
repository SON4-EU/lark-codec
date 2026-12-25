#include <map>
#include "codec.hpp"
#include "sched.hpp"

// Frame header: fixed small fields, one byte each where possible.
void packHdr(std::vector<u8>& o, const FrameHdr& h) {
  for (int i = 0; i < 4; i++) o.push_back(h.poc >> (8 * i));
  o.push_back(h.layer | h.isI << 7);
  o.push_back(h.qp);
  o.push_back(h.qgLog | h.nref[0] << 3);
  o.push_back(h.nref[1] | h.tq << 3);
  for (int l = 0; l < 2; l++) for (int i = 0; i < h.nref[l]; i++) o.push_back(h.refSlot[l][i]);
  o.push_back(h.storeSlot);
  o.push_back((h.ctxLoad & 15) | (h.ctxSave & 15) << 4);
}
bool unpackHdr(const u8*& p, const u8* e, FrameHdr& h) {
  if (e - p < 8) return false;
  h.poc = (int)(p[0] | p[1] << 8 | p[2] << 16 | (u32)p[3] << 24);
  h.layer = p[4] & 127; h.isI = p[4] >> 7; h.qp = p[5];
  h.qgLog = p[6] & 7; h.nref[0] = p[6] >> 3; h.nref[1] = p[7] & 7; h.tq = p[7] >> 3 & 1;
  p += 8;
  if (h.poc < 0 || h.qp > 51 || h.qgLog < 3 || h.qgLog > 6 || h.nref[0] > MAXREF || h.nref[1] > MAXREF) return false;
  if (h.isI ? (h.nref[0] || h.nref[1]) : !(h.nref[0] && h.nref[1])) return false;
  if (e - p < h.nref[0] + h.nref[1] + 2) return false;
  for (int l = 0; l < 2; l++) for (int i = 0; i < h.nref[l]; i++) if ((h.refSlot[l][i] = *p++) >= NSLOT) return false;
  h.storeSlot = *p++;
  h.ctxLoad = *p & 15; h.ctxSave = *p >> 4; p++;
  if (h.storeSlot != 255 && h.storeSlot >= NSLOT) return false;
  if ((h.ctxLoad != 15 && h.ctxLoad >= NCTXSLOT) || (h.ctxSave != 15 && h.ctxSave >= NCTXSLOT)) return false;
  return true;
}

namespace {
struct FrameDec {
  FrameCtx fc; Ctxs* t; Dec c; QpState q; int qgLog; bool tq;
  alignas(32) i16 cy[64 * 64], cb[32 * 32], cr[32 * 32];
  FrameDec(FrameCtx& f, Ctxs* ctx, const u8* d, size_t n, const FrameHdr& h) : fc(f), t(ctx), c(d, n), qgLog(h.qgLog), tq(h.tq) {
    q.last = h.qp;
    memset(cy, 0, sizeof cy); memset(cb, 0, sizeof cb); memset(cr, 0, sizeof cr);
  }
  void cu(int x, int y, int lw, int lh) {
    CU u; u.x = x; u.y = y; u.lw = lw; u.lh = lh;
    Syn<Dec> s(c, *t, fc, q, qgLog, tq);
    s.pred(u);
    s.resi(u, cy, cb, cr);
    fc.f->fill(u);
    reconCU(fc, u, cy, cb, cr);
    if (u.cbf & 15) for (int j = 0; j < 1 << lh; j++) memset(cy + ((y & 63) + j) * 64 + (x & 63), 0, sizeof(i16) << lw);
    for (int p = 0; p < 2; p++)
      if ((u.cbf >> (4 + p)) & 1) for (int j = 0; j < 1 << (lh - 1); j++) memset((p ? cr : cb) + ((y & 63) / 2 + j) * 32 + (x & 63) / 2, 0, sizeof(i16) << (lw - 1));
  }
  void node(int x, int y, int ls) {
    Frame& f = *fc.f;
    if (x >= f.w || y >= f.h) return;
    if (ls >= qgLog) q.pending = true;
    Syn<Dec> s(c, *t, fc, q, qgLog, tq);
    int p = s.partition(x, y, ls, 0), hs = 1 << (ls - 1);
    if (p == 0) cu(x, y, ls, ls);
    else if (p == 1) for (int i = 0; i < 4; i++) node(x + (i & 1) * hs, y + (i >> 1) * hs, ls - 1);
    else if (p == 2) { cu(x, y, ls, ls - 1); if (y + hs < f.h) cu(x, y + hs, ls, ls - 1); }
    else { cu(x, y, ls - 1, ls); if (x + hs < f.w) cu(x + hs, y, ls - 1, ls); }
  }
  void run() {
    for (int y = 0; y < fc.f->h; y += CTU) for (int x = 0; x < fc.f->w; x += CTU) node(x, y, 6);
  }
};
struct Slot { FrameP f; JobP job; };
struct CtxSlot { std::shared_ptr<Ctxs> t; JobP job; };
u32 rd32(const u8* p) { return p[0] | p[1] << 8 | p[2] << 16 | (u32)p[3] << 24; }
}  // namespace

bool decodeStream(const u8* p, size_t n, int threads, std::function<void(const StreamHdr&)> onHeader,
                  std::function<void(const Image&)> onFrame, std::string& err) {
  const u8* e = p + n;
  if (n < 16 || memcmp(p, "LARK", 4) || p[4] != 1) { err = "not a Lark stream"; return false; }
  StreamHdr sh;
  sh.w = p[6] | p[7] << 8; sh.h = p[8] | p[9] << 8;
  sh.fpsN = p[10] | p[11] << 8 | p[12] << 16; sh.fpsD = p[13] | p[14] << 8;
  if (sh.w < 1 || sh.h < 1 || sh.w > 16384 || sh.h > 16384) { err = "bad picture size"; return false; }
  p += 16;
  onHeader(sh);
  int W = (sh.w + 7) & ~7, H = (sh.h + 7) & ~7;
  Slot slot[NSLOT]; CtxSlot cs[NCTXSLOT];
  std::map<int, Slot> pending;  // decoded, not shown yet
  int next = 0;
  bool ok = true;
  Sched sched(std::max(1, threads));
  auto emit = [&](bool all) {
    Image im; im.init(sh.w, sh.h);
    while (!pending.empty() && (all || pending.begin()->first == next)) {
      auto it = pending.begin();
if (!all && pending.size() < 24 && !sched.isDone(it->second.job)) break;
      sched.wait(it->second.job);
      u8* o = im.d.data();
      for (int c = 0; c < 3; c++) {
        const Plane& P = it->second.f->pl[c];
        int w = c ? (sh.w + 1) / 2 : sh.w, h = c ? (sh.h + 1) / 2 : sh.h;
        for (int y = 0; y < h; y++, o += w) memcpy(o, P.p + y * P.st, w);
      }
      onFrame(im);
      next = it->first + 1;
      pending.erase(it);
    }
  };
  std::deque<JobP> flight;
  while (e - p >= 4) {
    u32 sz = rd32(p); p += 4;
    if (sz > (size_t)(e - p)) { err = "stream ends in the middle of a picture"; ok = false; break; }
    const u8 *q = p, *qe = p + sz;
    p += sz;
    FrameHdr h;
    if (!unpackHdr(q, qe, h) || h.poc < next || pending.count(h.poc)) { err = "damaged picture header"; ok = false; break; }
    FrameP f = std::make_shared<Frame>();
    JobP job = std::make_shared<Job>();
    std::vector<FrameP> hold;
    std::shared_ptr<FrameCtx> fc = std::make_shared<FrameCtx>();
    f->poc = h.poc; f->isI = h.isI;
    bool bad = false;
    fc->sameLists = !h.isI && h.nref[0] == h.nref[1];
    for (int l = 0; l < 2 && !bad; l++) {
      f->nref[l] = h.nref[l];
      for (int i = 0; i < h.nref[l]; i++) {
        Slot& s = slot[h.refSlot[l][i]];
        if (!s.f || s.f->poc == h.poc) { bad = true; break; }
        fc->refs[l][i] = s.f.get(); hold.push_back(s.f); job->deps.push_back(s.job);
        f->refPoc[l][i] = s.f->poc;
        if (h.refSlot[0][i] != h.refSlot[1][i]) fc->sameLists = false;
      }
    }
    std::shared_ptr<Ctxs> in;
    if (h.ctxLoad != 15) { if (!cs[h.ctxLoad].t) bad = true; else { in = cs[h.ctxLoad].t; job->deps.push_back(cs[h.ctxLoad].job); } }
    if (bad) { err = "picture refers to missing data"; ok = false; break; }
    std::shared_ptr<Ctxs> out = std::make_shared<Ctxs>();
    std::shared_ptr<bool> fin;
    job->run = [=] {
      f->init(W, H);
      *out = in ? *in : Ctxs(h.isI);
      fc->f = f.get();
      std::unique_ptr<FrameDec> d(new FrameDec(*fc, out.get(), q, qe - q, h));
      d->run();
      deblock(*f);
      if (h.storeSlot != 255) for (auto& P : f->pl) P.extend();
      (void)hold;
    };
    if (h.ctxSave != 15) { cs[h.ctxSave].t = out; cs[h.ctxSave].job = job; }
    if (h.storeSlot != 255) { slot[h.storeSlot].f = f; slot[h.storeSlot].job = job; }
    pending[h.poc] = Slot{f, job};
    sched.add(job);
    flight.push_back(job);
    if (flight.size() > 24) { sched.wait(flight.front()); flight.pop_front(); }
    emit(false);
    if (pending.size() > 64) { err = "pictures out of order"; ok = false; break; }
  }
  if (ok && e != p) { err = "trailing bytes"; ok = false; }
  emit(true);
  return ok;
}

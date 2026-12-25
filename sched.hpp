// Small dependency scheduler: jobs run as soon as everything they depend on is done.
#pragma once
#ifndef LARK_NO_THREADS
#include <condition_variable>
#include <mutex>
#include <thread>
#endif
#include <deque>
#include <functional>
#include <memory>
#include <vector>
struct Job {
  std::function<void()> run;
  std::vector<std::shared_ptr<Job>> deps;
  bool started = false, done = false;
};
typedef std::shared_ptr<Job> JobP;
#ifdef LARK_NO_THREADS
struct Sched {
  explicit Sched(int) {}
  void add(JobP j) { j->run(); j->done = true; j->deps.clear(); j->run = nullptr; }
  void wait(const JobP&) {}
  bool isDone(const JobP&) { return true; }
};
#else
struct Sched {
  std::mutex m;
  std::condition_variable cv;
  std::deque<JobP> q;
  std::vector<std::thread> th;
  bool stop = false;
  explicit Sched(int n) { for (int i = 0; i < n; i++) th.emplace_back([this] { loop(); }); }
  ~Sched() {
    { std::lock_guard<std::mutex> l(m); stop = true; }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
  void add(JobP j) { { std::lock_guard<std::mutex> l(m); q.push_back(j); } cv.notify_all(); }
  void wait(const JobP& j) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return j->done; }); }
  bool isDone(const JobP& j) { std::lock_guard<std::mutex> l(m); return j->done; }
  void loop() {
    std::unique_lock<std::mutex> l(m);
    for (;;) {
      JobP j;
      for (auto it = q.begin(); it != q.end(); ++it) {
        bool ok = true;
        for (auto& d : (*it)->deps) if (!d->done) { ok = false; break; }
        if (ok) { j = *it; q.erase(it); break; }
      }
      if (!j) { if (stop && q.empty()) return; cv.wait(l); continue; }
      l.unlock();
      j->run();
      l.lock();
      j->done = true; j->deps.clear(); j->run = nullptr;
      cv.notify_all();
    }
  }
};
#endif

// Opt-in binary-bisection hot-path timer (ARC_BISECT=1: async wall spans; ARC_BISECT=2: boundary-synced GPU+wall spans).
// Zero overhead when ARC_BISECT is unset or 0.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace zbisect {

inline int mode() {
  static const int m = getenv("ARC_BISECT") ? atoi(getenv("ARC_BISECT")) : 0;
  return m;
}
inline bool enabled() { return mode() > 0; }
inline bool sync_coarse() { return mode() >= 2; }
inline bool sync_fine() { return mode() >= 3; }

struct SpanStat {
  uint64_t calls = 0;
  uint64_t wall_ns = 0;
};

struct Tracker {
  std::mutex mu;
  std::unordered_map<std::string, SpanStat> spans;
  uint64_t total_wall_ns = 0;

  void reset() {
    std::lock_guard<std::mutex> lk(mu);
    spans.clear();
    total_wall_ns = 0;
  }

  void add(const char* name, uint64_t ns) {
    std::lock_guard<std::mutex> lk(mu);
    auto& s = spans[name];
    s.calls += 1;
    s.wall_ns += ns;
  }

  void add_total(uint64_t ns) {
    std::lock_guard<std::mutex> lk(mu);
    total_wall_ns += ns;
  }

  void print_json(const char* label) {
    std::lock_guard<std::mutex> lk(mu);
    if (spans.empty() && total_wall_ns == 0) return;
    printf("BISECT_JSON %s {\"total_wall_ms\":%.3f,\"spans\":{", label, total_wall_ns / 1e6);
    bool first = true;
    for (const auto& kv : spans) {
      if (!first) printf(",");
      first = false;
      printf("\"%s\":{\"calls\":%llu,\"wall_ms\":%.3f}", kv.first.c_str(),
             (unsigned long long)kv.second.calls, kv.second.wall_ns / 1e6);
    }
    printf("}}\n");
    fflush(stdout);
  }
};

inline Tracker& tracker() {
  static Tracker t;
  return t;
}

template <typename SyncFn>
struct Scope {
  const char* name;
  SyncFn sync_fn;
  int min_sync_level;
  bool active;
  std::chrono::steady_clock::time_point t0;

  Scope(const char* n, SyncFn fn, int sync_lvl = 2, bool pre_sync = false)
      : name(n), sync_fn(fn), min_sync_level(sync_lvl), active(enabled()) {
    if (active) {
      if (pre_sync && mode() >= min_sync_level) sync_fn();
      t0 = std::chrono::steady_clock::now();
    }
  }
  ~Scope() {
    if (!active) return;
    if (mode() >= min_sync_level) sync_fn();
    const uint64_t ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    tracker().add(name, ns);
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

}  // namespace zbisect

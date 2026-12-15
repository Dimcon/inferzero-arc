// Spec 0003 REQ-4: Benchmark-Gated Static-Subgraph Mutable Level Zero Command-List Replay.
//
// Controlled by ARC_SUBGRAPH_REPLAY (default 0 = off):
//   0 : disabled (zero overhead: single thread-local bool check on hot paths)
//   1 : full static-subgraph replay across all fixed decode segments between DEVSYNC / copy / host-read cuts
//       (automatically pauses around layer_moe whenever experts are streamed / !all_in_ok)
//   2 : strict non-MoE static-subgraph replay (always pauses around layer_moe, replaying GDN/QSA/HC/Head only)
//
// Diagnostics:
//   ARC_SUBGRAPH_STATS=1   : detailed per-phase host timing (note / update / append / wait) at exit
//   ARC_SUBGRAPH_BARRIER=1 : append an explicit zeCommandListAppendBarrier after each immAppend (default 0)
//
// Key design differences vs upstream's removed ARC_REPLAY (zero/replay.h, removed 2026-12-05):
//   1. Works on tensor-parallel multi-GPU shards (--gpus 2 --split tensor + ARC_TP_DEVSYNC=1): each GPU Dev owns
//      an independent SubgraphReplay on its shard thread, appending recorded in-order mutable command lists onto
//      d.cl via zeCommandListImmediateAppendCommandListsExp so DEVSYNC copies, barriers, zex_write and zex_wait
//      remain in strict FIFO order on d.cl with zero cross-queue races.
//   2. Shadow argument & group-size tracking in clrt.h: while inside an active decode step, clSetKernelArg and
//      clEnqueueNDRangeKernel update ZKernel's shadow state without calling zeKernelSetArgumentValue or
//      zeKernelSetGroupSize into the driver (eliminating ~4,000+ redundant L0 calls/GPU/tok across shared kernels).
//      Any subsequent record, fallback, or non-replay launch automatically flushes dirty shadow state first.
//   3. Zero-update fast path + zero per-segment host events: segments whose args/grid/lws did not change (71 of 81
//      segments on Qwen4 decode @ 512: all 30 GDN, all 40 all-in MoE, and Head) skip zeCommandListUpdateMutableCommandsExp
//      and zeCommandListClose entirely and emit a single immAppend(d.cl, 1, &g.l, nullptr, ...).
//      Reuse safety before mutating a command list is tracked via d.sync_gen (incremented by every zrt::sync(),
//      including logits_read at the end of every decode step), avoiding per-segment host-visible event signals.
//   4. Zero per-step heap allocations: segments are indexed O(1) by sequential segment ordinal `seg_no` into a
//      small per-slot/per-shape entry list, with pre-reserved scratch buffers for notes and mutable descriptors.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace zrt {

static_assert(std::is_trivially_copyable_v<ZKernel::Arg>, "ZKernel::Arg must stay trivially copyable");

inline int sg_mode() {
  static const int m = [] {
    const char* e = getenv("ARC_SUBGRAPH_REPLAY");
    if (!e || !*e) return 0;
    const int v = atoi(e);
    return v == 2 ? 2 : (v != 0 ? 1 : 0);
  }();
  return m;
}
inline bool sg_stats_timing() {
  static const bool on = getenv("ARC_SUBGRAPH_STATS") && atoi(getenv("ARC_SUBGRAPH_STATS")) != 0;
  return on;
}
inline bool sg_extra_barrier() {
  static const bool on = getenv("ARC_SUBGRAPH_BARRIER") && atoi(getenv("ARC_SUBGRAPH_BARRIER")) != 0;
  return on;
}

// Level Zero ZE_experimental_mutable_command_list (1.9+) ABI structures & function pointers (no libze-dev required).
struct SgFns {
  struct ListDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC = 0x00020016
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t flags;
  };
  struct IdDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC = 0x00020017
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t flags;  // bit 0: args, bit 1: group_count, bit 2: group_size
  };
  struct CmdsDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC = 0x00020018
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t flags;
  };
  struct ArgDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_KERNEL_ARGUMENT_EXP_DESC = 0x00020019
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    uint32_t argIndex;
    size_t argSize;
    const void* pArgValue;
  };
  struct CountDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_GROUP_COUNT_EXP_DESC = 0x0002001A
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    const ze_group_count_t* pGroupCount;
  };
  struct SizeDesc {  // ZE_STRUCTURE_TYPE_MUTABLE_GROUP_SIZE_EXP_DESC = 0x0002001B
    ze_structure_type_t stype;
    const void* pNext;
    uint64_t commandId;
    uint32_t groupSizeX, groupSizeY, groupSizeZ;
  };
  struct DevProps {  // ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_PROPERTIES = 0x00020015
    ze_structure_type_t stype;
    void* pNext;
    uint32_t mutableCommandListFlags;
    uint32_t mutableCommandFlags;
  };
  struct ExtProps {
    char name[256];
    uint32_t version;
  };
  ze_result_t(__stdcall* next_id)(ze_command_list_handle_t, const IdDesc*, uint64_t*) = nullptr;
  ze_result_t(__stdcall* update)(ze_command_list_handle_t, const CmdsDesc*) = nullptr;
  bool ok = false;
};

static_assert(offsetof(SgFns::ArgDesc, pNext) == offsetof(SgFns::CountDesc, pNext), "pNext layout mismatch");
static_assert(offsetof(SgFns::ArgDesc, pNext) == offsetof(SgFns::SizeDesc, pNext), "pNext layout mismatch");

inline SgFns& sg_fns() {
  static SgFns f = [] {
    SgFns s;
    void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
    const char* why = nullptr;
    if (!zl || !driver) why = "no Level Zero loader";
    bool ext_ok = false;
    if (!why) {
      typedef ze_result_t(__stdcall * PFN_exts)(ze_driver_handle_t, uint32_t*, SgFns::ExtProps*);
      auto exts = (PFN_exts)plat::dl_sym(zl, "zeDriverGetExtensionProperties");
      uint32_t n = 0;
      if (exts && exts(driver, &n, nullptr) == ZE_RESULT_SUCCESS && n) {
        std::vector<SgFns::ExtProps> ep(n);
        if (exts(driver, &n, ep.data()) == ZE_RESULT_SUCCESS) {
          for (uint32_t i = 0; i < n; ++i)
            if (strncmp(ep[i].name, "ZE_experimental_mutable_command_list", 256) == 0) {
              ext_ok = true;
              break;
            }
        }
      }
      if (!ext_ok) why = "driver does not expose ZE_experimental_mutable_command_list";
    }
    if (!why) {
      typedef ze_result_t(__stdcall * PFN_ext)(ze_driver_handle_t, const char*, void**);
      auto ext = (PFN_ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress");
      auto find = [&](const char* name) -> void* {
        void* p = plat::dl_sym(zl, name);
        if (!p && ext) ext(driver, name, &p);
        return p;
      };
      s.next_id = (decltype(s.next_id))find("zeCommandListGetNextCommandIdExp");
      s.update = (decltype(s.update))find("zeCommandListUpdateMutableCommandsExp");
      if (!s.next_id || !s.update)
        why = "missing zeCommandListGetNextCommandIdExp / zeCommandListUpdateMutableCommandsExp";
      else if (!batch_fns(false).ok)
        why = "driver lacks zeCommandListImmediateAppendCommandListsExp";
    }
    s.ok = !why;
    if (s.ok)
      zlog::eprintf("inferzero: ARC_SUBGRAPH_REPLAY=%d: static-subgraph mutable L0 replay active (%s)%s\n",
                    sg_mode(), sg_mode() == 2 ? "non-MoE only" : "all static segments incl. all-in MoE",
                    sg_extra_barrier() ? " [extra barrier]" : "");
    else
      zlog::eprintf("inferzero: ARC_SUBGRAPH_REPLAY=%d unavailable: %s\n", sg_mode(), why);
    return s;
  }();
  return f;
}

inline constexpr size_t kSgMaxLists = 2048;     // max cached mutable lists per GPU
inline constexpr size_t kSgMaxEntriesPerSeg = 8; // max (slot, shape) variants per segment ordinal
inline constexpr uint32_t kSgMutAll = 1u | 2u | 4u;  // arguments | group_count | group_size

// Global counters printed once at exit when ARC_SUBGRAPH_REPLAY != 0.
struct SgStats {
  std::atomic<uint64_t> steps_replayed{0};
  std::atomic<uint64_t> steps_recorded{0};
  std::atomic<uint64_t> lists_recorded{0};
  std::atomic<uint64_t> segs_zero_upd{0};
  std::atomic<uint64_t> segs_updated{0};
  std::atomic<uint64_t> segs_recorded{0};
  std::atomic<uint64_t> segs_fallback{0};
  std::atomic<uint64_t> args_updated{0};
  std::atomic<uint64_t> grids_updated{0};
  std::atomic<uint64_t> kernels_captured{0};
  std::atomic<uint64_t> kernels_untracked{0};
  std::atomic<uint64_t> sync_waits{0};
  std::atomic<uint64_t> note_ns{0}, upd_ns{0}, app_ns{0}, wait_ns{0};
};
inline SgStats sg_stats;

inline void sg_register_exit_stats() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::atexit([] {
      const uint64_t st = sg_stats.steps_replayed.load() + sg_stats.steps_recorded.load();
      if (!st) return;
      const double per = 1.0 / (double)st;
      zlog::eprintf(
          "inferzero: ARC_SUBGRAPH_REPLAY=%d stats: %llu steps (%llu pure-replay, %llu recorded), "
          "%llu lists created; segs/step: %.1f zero-upd, %.1f mutated, %.1f rec, %.1f fallback; "
          "%.1f args/step + %.1f grids/step updated; %.1f kernels/step captured (%llu untracked), %llu reuse-waits\n",
          sg_mode(), (unsigned long long)st, (unsigned long long)sg_stats.steps_replayed.load(),
          (unsigned long long)sg_stats.steps_recorded.load(), (unsigned long long)sg_stats.lists_recorded.load(),
          sg_stats.segs_zero_upd.load() * per, sg_stats.segs_updated.load() * per,
          sg_stats.segs_recorded.load() * per, sg_stats.segs_fallback.load() * per,
          sg_stats.args_updated.load() * per, sg_stats.grids_updated.load() * per,
          sg_stats.kernels_captured.load() * per, (unsigned long long)sg_stats.kernels_untracked.load(),
          (unsigned long long)sg_stats.sync_waits.load());
      if (sg_stats_timing()) {
        zlog::eprintf(
            "inferzero: ARC_SUBGRAPH_STATS: host/step: note %.1f us, update %.1f us, append %.1f us, wait %.1f us\n",
            sg_stats.note_ns.load() / 1000.0 * per, sg_stats.upd_ns.load() / 1000.0 * per,
            sg_stats.app_ns.load() / 1000.0 * per, sg_stats.wait_ns.load() / 1000.0 * per);
      }
    });
  });
}

struct SgCmd {
  ZKernel* k = nullptr;
  uint64_t id = 0;
  ze_group_count_t gc{};
  uint32_t ls[3]{};
  std::vector<ZKernel::Arg> args;
};

struct SgSeg {
  ze_command_list_handle_t l = nullptr;
  uint32_t gen = 0;            // zrt::mem_gen when recorded
  uint32_t mut_flags = 0;      // mutable command id flags accepted when recorded
  uint64_t submit_sync_gen = 0; // Dev::sync_gen when last appended to d.cl
  bool submitted = false;      // appended at least once
  std::vector<SgCmd> cmds;
};

struct SgNote {
  ZKernel* k;
  ze_group_count_t gc;
  uint32_t ls[3];
  uint32_t a0, na;
};

struct SgCacheEntry {
  int slot_id = -1;
  uint64_t shape = 0;
  std::vector<SgSeg> segs;  // normally 1 list; up to 2 if mutated twice within same sync_gen
};

struct SgCacheSlot {
  std::vector<SgCacheEntry> entries;
};

struct SubgraphReplay {
  // O(1) lookup by sequential segment index within a decode step.
  std::vector<SgCacheSlot> by_seg;
  // Current segment being accumulated.
  std::vector<SgNote> notes;
  std::vector<ZKernel::Arg> note_args;
  uint64_t shape = 0;
  // Pre-reserved scratch buffers for zeCommandListUpdateMutableCommandsExp (zero allocs per step).
  std::vector<SgFns::ArgDesc> argd;
  std::vector<SgFns::CountDesc> cntd;
  std::vector<SgFns::SizeDesc> sized;
  std::vector<void*> chain;
  // Ownership & concurrency state:
  //   0 = idle, 1 = claimed (transitioning), 2 = active step on `owner`
  std::atomic<int> state{0};
  std::atomic<std::thread::id> owner{};
  std::atomic<bool> stale{false};
  bool dev_known = false;
  bool dev_ok = false;
  bool off = false;
  bool in_seg = false;
  bool step_rec = false;
  int recs_in_row = 0;
  int slot_id = 0;
  uint32_t ord = 0;
  uint32_t pref_mut_flags = kSgMutAll;
  size_t seg_no = 0;
  size_t n_lists = 0;

  SubgraphReplay() {
    by_seg.reserve(128);
    notes.reserve(32);
    note_args.reserve(512);
    argd.reserve(64);
    cntd.reserve(16);
    sized.reserve(16);
    chain.reserve(96);
  }

  bool mine_active() const {
    return state.load(std::memory_order_acquire) == 2 &&
           owner.load(std::memory_order_acquire) == std::this_thread::get_id();
  }
};

// Push any deferred shadow args / group size on `k` to the underlying Level Zero kernel handle `k->k`.
inline void sg_sync_kernel(ZKernel* k) {
  if (!k) return;
  if (k->ze_dirty) {
    for (size_t i = 0; i < k->args.size(); ++i) {
      ZKernel::Arg& a = k->args[i];
      if (a.set && !a.ze_synced) {
        ZE_CHECK(zeKernelSetArgumentValue(k->k, (uint32_t)i, a.sz, a.v));
        a.ze_synced = true;
      }
    }
    k->ze_dirty = false;
  }
  if (k->ze_gs_dirty) {
    ZE_CHECK(zeKernelSetGroupSize(k->k, k->gx, k->gy, k->gz));
    k->ze_gs_dirty = false;
  }
}

inline bool sg_trackable(ZKernel* k) {
  if (!k || k->sg_untracked || k->alt || k->grf_own) return false;
  if (k->sg_nargs < 0) {
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STYPE_KERNEL_PROPERTIES;
    k->sg_nargs = zeKernelGetProperties(k->k, &kp) == ZE_RESULT_SUCCESS ? (int)kp.numKernelArgs : 0;
  }
  if (k->sg_nargs <= 0 || (int)k->args.size() < k->sg_nargs) return false;
  for (int i = 0; i < k->sg_nargs; ++i)
    if (!k->args[i].set) return false;
  return true;
}

inline void sg_clear_notes(SubgraphReplay& r) {
  r.notes.clear();
  r.note_args.clear();
  r.shape = 0;
}

inline void sg_sync_before_destroy(Dev& d, SgSeg& g) {
  if (!g.submitted) return;
  if (g.submit_sync_gen == d.sync_gen.load(std::memory_order_acquire)) {
    if (&d == &D()) {
      sync();
    } else {
      const uint64_t lim = wait_limit_ns();
      zeCommandListHostSynchronize(d.cl, lim);
      d.sync_gen.fetch_add(1, std::memory_order_release);
    }
  }
}

inline void sg_drop_seg(Dev& d, SubgraphReplay& r, SgSeg& g) {
  if (g.l) {
    sg_sync_before_destroy(d, g);
    zeCommandListDestroy(g.l);
    g.l = nullptr;
    if (r.n_lists) --r.n_lists;
  }
  g.submitted = false;
  g.cmds.clear();
}

inline void sg_drop_lists(Dev& d, SubgraphReplay& r) {
  for (SgCacheSlot& sl : r.by_seg) {
    for (SgCacheEntry& e : sl.entries)
      for (SgSeg& g : e.segs) sg_drop_seg(d, r, g);
    sl.entries.clear();
  }
  r.by_seg.clear();
  r.n_lists = 0;
}

inline void sg_drop_all_dev(Dev& d) {
  SubgraphReplay* rp = d.sg.load(std::memory_order_acquire);
  if (!rp) return;
  if (&d != &D()) {
    rp->stale.store(true, std::memory_order_release);
    return;
  }
  int idle = 0;
  if (rp->state.compare_exchange_strong(idle, 1, std::memory_order_acq_rel)) {
    sg_drop_lists(d, *rp);
    rp->stale.store(false, std::memory_order_release);
    rp->state.store(0, std::memory_order_release);
  } else {
    rp->stale.store(true, std::memory_order_release);
  }
}

inline void sg_on_kernel_release() {
  for (Dev* dv : devs)
    if (dv && dv->sg.load(std::memory_order_acquire)) sg_drop_all_dev(*dv);
}

inline void sg_append_kernel_direct(Dev& d, ZKernel* k, const ze_group_count_t* gc) {
  flush(d);
  ze_result_t e = zeCommandListAppendLaunchKernel(d.cl, k->k, gc, nullptr, 0, nullptr);
  idle_to_work();
  for (int i = 0; e == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY && i < 8 && &d == &D() && oom_hook && oom_hook(); ++i)
    e = zeCommandListAppendLaunchKernel(d.cl, k->k, gc, nullptr, 0, nullptr);
  if (e != ZE_RESULT_SUCCESS) {
    LOG_ERR("Level Zero error 0x%x%s launching %s (subgraph fallback)\n", e, ze_result_text(e), k->name.c_str());
    if (e != 0x70000001u && ze_fail_hook) ze_fail_hook();
    gpufail::ze_exit(e, "launching " + k->name);
  }
}

// Push each note's exact args & group size to its kernel handle and run `fn(j, note)`.
// Marks touched kernels dirty so any subsequent non-replay call cleanly re-syncs from ZKernel::args.
template <class Fn>
inline bool sg_each_note(SubgraphReplay& r, Fn fn) {
  bool ok = true;
  for (size_t j = 0; j < r.notes.size() && ok; ++j) {
    const SgNote& n = r.notes[j];
    ZKernel* k = n.k;
    for (uint32_t i = 0; i < n.na; ++i) {
      const ZKernel::Arg& a = r.note_args[n.a0 + i];
      ZE_CHECK(zeKernelSetArgumentValue(k->k, i, a.sz, a.v));
      if (i < k->args.size()) k->args[i].ze_synced = false;
    }
    ZE_CHECK(zeKernelSetGroupSize(k->k, n.ls[0], n.ls[1], n.ls[2]));
    k->ze_dirty = true;
    k->ze_gs_dirty = true;
    ok = fn(j, n);
  }
  return ok;
}

inline void sg_emit(Dev& d, SubgraphReplay& r) {
  sg_each_note(r, [&](size_t, const SgNote& n) {
    sg_append_kernel_direct(d, n.k, &n.gc);
    return true;
  });
}

inline void sg_append_seg(Dev& d, SgSeg& g) {
  flush(d);
  const auto t0 = sg_stats_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const BatchAppend app = batch_append_for(d);
  ze_result_t e = app(d.cl, 1, &g.l, nullptr, 0, nullptr);
  idle_to_work();
  for (int i = 0; e == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY && i < 8 && &d == &D() && oom_hook && oom_hook(); ++i)
    e = app(d.cl, 1, &g.l, nullptr, 0, nullptr);
  ZE_CHECK(e);
  if (sg_extra_barrier()) ZE_CHECK(zeCommandListAppendBarrier(d.cl, nullptr, 0, nullptr));
  g.submit_sync_gen = d.sync_gen.load(std::memory_order_relaxed);
  g.submitted = true;
  if (sg_stats_timing())
    sg_stats.app_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

inline bool sg_same(const SgSeg& g, const SubgraphReplay& r) {
  if (g.cmds.size() != r.notes.size()) return false;
  for (size_t j = 0; j < g.cmds.size(); ++j) {
    const SgCmd& c = g.cmds[j];
    const SgNote& n = r.notes[j];
    if (c.k != n.k || c.args.size() != n.na) return false;
    for (uint32_t i = 0; i < n.na; ++i)
      if (c.args[i].sz != r.note_args[n.a0 + i].sz) return false;
  }
  return true;
}

inline bool sg_has_diff(const SgSeg& g, const SubgraphReplay& r) {
  for (size_t j = 0; j < r.notes.size(); ++j) {
    const SgNote& n = r.notes[j];
    const SgCmd& c = g.cmds[j];
    if (c.gc.groupCountX != n.gc.groupCountX || c.gc.groupCountY != n.gc.groupCountY ||
        c.gc.groupCountZ != n.gc.groupCountZ)
      return true;
    if (c.ls[0] != n.ls[0] || c.ls[1] != n.ls[1] || c.ls[2] != n.ls[2]) return true;
    for (uint32_t i = 0; i < n.na; ++i) {
      const ZKernel::Arg& now = r.note_args[n.a0 + i];
      if (memcmp(c.args[i].v, now.v, now.sz) != 0) return true;
    }
  }
  return false;
}

inline bool sg_record(Dev& d, SubgraphReplay& r, SgSeg& g, uint32_t gen) {
  const SgFns::ListDesc md{(ze_structure_type_t)0x00020016, nullptr, 0};
  BatchFns::ListDesc ld{0xfu /* ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC */, &md, r.ord, 8 /* ZE_COMMAND_LIST_FLAG_IN_ORDER */};
  if (batch_fns(false).create(ctx_of(d), d.dev, &ld, &g.l) != ZE_RESULT_SUCCESS) return false;
  ++r.n_lists;
  g.cmds.clear();
  g.cmds.reserve(r.notes.size());

  uint32_t id_flags = r.pref_mut_flags;
  const bool ok = sg_each_note(r, [&](size_t j, const SgNote& n) {
    SgCmd c;
    c.k = n.k;
    c.gc = n.gc;
    c.ls[0] = n.ls[0], c.ls[1] = n.ls[1], c.ls[2] = n.ls[2];
    c.args.assign(r.note_args.begin() + n.a0, r.note_args.begin() + n.a0 + n.na);
    SgFns::IdDesc idd{(ze_structure_type_t)0x00020017, nullptr, id_flags};
    ze_result_t ir = sg_fns().next_id(g.l, &idd, &c.id);
    if (ir != ZE_RESULT_SUCCESS && j == 0 && id_flags == kSgMutAll) {
      for (uint32_t fb : {1u | 2u, 1u}) {
        idd.flags = fb;
        ir = sg_fns().next_id(g.l, &idd, &c.id);
        if (ir == ZE_RESULT_SUCCESS) {
          id_flags = fb;
          r.pref_mut_flags = fb;
          break;
        }
      }
    }
    if (ir != ZE_RESULT_SUCCESS ||
        zeCommandListAppendLaunchKernel(g.l, n.k->k, &n.gc, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS)
      return false;
    g.cmds.push_back(std::move(c));
    return true;
  });

  if (!ok || batch_fns(false).close(g.l) != ZE_RESULT_SUCCESS) {
    g.submitted = false;
    sg_drop_seg(d, r, g);
    return false;
  }
  g.gen = gen;
  g.mut_flags = id_flags;
  g.submitted = false;
  sg_append_seg(d, g);
  ++sg_stats.lists_recorded;
  ++sg_stats.segs_recorded;
  r.step_rec = true;
  return true;
}

inline bool sg_update_and_append(Dev& d, SubgraphReplay& r, SgSeg& g) {
  const auto t0 = sg_stats_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  r.argd.clear();
  r.cntd.clear();
  r.sized.clear();
  for (size_t j = 0; j < r.notes.size(); ++j) {
    const SgNote& n = r.notes[j];
    SgCmd& c = g.cmds[j];
    if (c.gc.groupCountX != n.gc.groupCountX || c.gc.groupCountY != n.gc.groupCountY ||
        c.gc.groupCountZ != n.gc.groupCountZ) {
      if (!(g.mut_flags & 2u)) return false;
      c.gc = n.gc;
      r.cntd.push_back(SgFns::CountDesc{(ze_structure_type_t)0x0002001A, nullptr, c.id, &c.gc});
    }
    if (c.ls[0] != n.ls[0] || c.ls[1] != n.ls[1] || c.ls[2] != n.ls[2]) {
      if (!(g.mut_flags & 4u)) return false;
      c.ls[0] = n.ls[0], c.ls[1] = n.ls[1], c.ls[2] = n.ls[2];
      r.sized.push_back(SgFns::SizeDesc{(ze_structure_type_t)0x0002001B, nullptr, c.id, n.ls[0], n.ls[1], n.ls[2]});
    }
    for (uint32_t i = 0; i < n.na; ++i) {
      const ZKernel::Arg& now = r.note_args[n.a0 + i];
      if (memcmp(c.args[i].v, now.v, now.sz) != 0) {
        if (!(g.mut_flags & 1u)) return false;
        c.args[i] = now;
        r.argd.push_back(SgFns::ArgDesc{(ze_structure_type_t)0x00020019, nullptr, c.id, i, now.sz, c.args[i].v});
      }
    }
  }
  const size_t total = r.argd.size() + r.cntd.size() + r.sized.size();
  if (total) {
    r.chain.clear();
    r.chain.reserve(total);
    for (auto& a : r.argd) r.chain.push_back(&a);
    for (auto& a : r.cntd) r.chain.push_back(&a);
    for (auto& a : r.sized) r.chain.push_back(&a);
    for (size_t i = 0; i + 1 < total; ++i)
      *(const void**)((char*)r.chain[i] + offsetof(SgFns::ArgDesc, pNext)) = r.chain[i + 1];
    *(const void**)((char*)r.chain[total - 1] + offsetof(SgFns::ArgDesc, pNext)) = nullptr;
    const SgFns::CmdsDesc cd{(ze_structure_type_t)0x00020018, r.chain[0], 0};
    if (sg_fns().update(g.l, &cd) != ZE_RESULT_SUCCESS || batch_fns(false).close(g.l) != ZE_RESULT_SUCCESS)
      return false;
    sg_stats.args_updated += r.argd.size();
    sg_stats.grids_updated += r.cntd.size() + r.sized.size();
    ++sg_stats.segs_updated;
    if (sg_stats_timing())
      sg_stats.upd_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  } else {
    ++sg_stats.segs_zero_upd;
  }
  sg_append_seg(d, g);
  return true;
}

inline void sg_seg_end(Dev& d, SubgraphReplay& r) {
  if (r.notes.empty() || r.in_seg) return;
  struct InSeg {
    bool& b;
    explicit InSeg(bool& x) : b(x) { b = true; }
    ~InSeg() { b = false; }
  } guard{r.in_seg};

  const size_t seg_idx = r.seg_no++;
  const uint32_t gen = mem_gen.load(std::memory_order_relaxed);
  const uint64_t cur_sync = d.sync_gen.load(std::memory_order_acquire);

  if (seg_idx >= r.by_seg.size()) r.by_seg.resize(seg_idx + 1);
  SgCacheSlot& slot = r.by_seg[seg_idx];
  SgCacheEntry* ent = nullptr;
  for (SgCacheEntry& e : slot.entries) {
    if (e.slot_id == r.slot_id && e.shape == r.shape) {
      ent = &e;
      break;
    }
  }
  if (!ent && slot.entries.size() < kSgMaxEntriesPerSeg) {
    slot.entries.push_back(SgCacheEntry{r.slot_id, r.shape, {}});
    ent = &slot.entries.back();
  }

  if (!ent) {
    sg_emit(d, r);
    ++sg_stats.segs_fallback;
    sg_clear_notes(r);
    return;
  }

  // Drop stale lists (memory freed since recording or hash collision).
  auto& segs = ent->segs;
  for (size_t i = 0; i < segs.size();) {
    if (segs[i].gen != gen || !sg_same(segs[i], r)) {
      sg_drop_seg(d, r, segs[i]);
      segs.erase(segs.begin() + (ptrdiff_t)i);
    } else {
      ++i;
    }
  }

  // Fast path: existing list(s) of this exact shape.
  if (!segs.empty()) {
    // Case 0: check zero-mutation fast path (71 of 81 segments on Qwen4 decode).
    for (SgSeg& g : segs) {
      if (!sg_has_diff(g, r)) {
        sg_append_seg(d, g);
        ++sg_stats.segs_zero_upd;
        sg_clear_notes(r);
        return;
      }
    }
    // Case 1: needs mutation -> find an idle list (submitted before the last zrt::sync()).
    SgSeg* target = nullptr;
    for (SgSeg& g : segs) {
      if (!g.submitted || g.submit_sync_gen != cur_sync) {
        target = &g;
        break;
      }
    }
    if (!target && segs.size() < 2 && r.n_lists < kSgMaxLists) {
      SgSeg fresh;
      if (sg_record(d, r, fresh, gen)) {
        segs.push_back(std::move(fresh));
        sg_clear_notes(r);
        return;
      }
    }
    if (!target) {
      // Both lists still in flight within same sync_gen: wait for d.cl before mutating.
      const auto tw = sg_stats_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      sync();
      ++sg_stats.sync_waits;
      if (sg_stats_timing())
        sg_stats.wait_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tw).count();
      target = &segs[0];
    }
    if (sg_update_and_append(d, r, *target)) {
      sg_clear_notes(r);
      return;
    }
    // Driver refused update (or needed an unsupported mutation flag): drop & re-record or fallback.
    const ptrdiff_t idx = target - segs.data();
    sg_drop_seg(d, r, *target);
    segs.erase(segs.begin() + idx);
  }

  // Record a new list for this segment shape.
  if (r.n_lists < kSgMaxLists) {
    SgSeg fresh;
    if (sg_record(d, r, fresh, gen)) {
      segs.push_back(std::move(fresh));
      sg_clear_notes(r);
      return;
    }
  }

  sg_emit(d, r);
  ++sg_stats.segs_fallback;
  sg_clear_notes(r);
}

inline void sg_flush(Dev& d) {
  SubgraphReplay* rp = d.sg.load(std::memory_order_acquire);
  if (!rp || !rp->mine_active()) return;
  if (rp->stale.exchange(false, std::memory_order_acq_rel)) sg_drop_lists(d, *rp);
  sg_seg_end(d, *rp);
}

inline void sg_flush_if(Dev& d) {
  if (__builtin_expect(sg_active_tl, 0)) sg_flush(d);
}

inline bool sg_launch(Dev& d, ZKernel* k, const ze_group_count_t& gc, const uint32_t ls[3]) {
  SubgraphReplay* rp = d.sg.load(std::memory_order_acquire);
  if (!rp || !rp->mine_active()) return false;
  SubgraphReplay& r = *rp;
  if (r.stale.exchange(false, std::memory_order_acq_rel)) sg_drop_lists(d, r);
  if (!sg_trackable(k)) {
    // Untracked kernel: flush the static segment before it, then run this kernel directly on d.cl.
    sg_seg_end(d, r);
    ++sg_stats.kernels_untracked;
    return false;
  }
  const auto t0 = sg_stats_timing() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const uint32_t na = (uint32_t)k->sg_nargs;
  const uint32_t a0 = (uint32_t)r.note_args.size();
  r.note_args.resize(a0 + na);
  memcpy(r.note_args.data() + a0, k->args.data(), (size_t)na * sizeof(ZKernel::Arg));
  r.notes.push_back(SgNote{k, gc, {ls[0], ls[1], ls[2]}, a0, na});
  r.shape = (r.shape ^ (uint64_t)(uintptr_t)k) * 0x100000001B3ull;
  r.shape = (r.shape ^ (uint64_t)na) * 0x100000001B3ull;
  ++sg_stats.kernels_captured;
  if (sg_stats_timing())
    sg_stats.note_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

inline bool sg_dev_probe(Dev& d, SubgraphReplay& r) {
  if (r.dev_known) return r.dev_ok;
  r.dev_known = true;
  if (!batch_append_for(d)) {
    zlog::eprintf("inferzero: ARC_SUBGRAPH_REPLAY on GPU %d: driver cannot append lists to immediate list; off\n",
                  d.index);
    return false;
  }
  // Find compute command queue group ordinal matching d.cl.
  uint32_t ng = 0;
  r.ord = (uint32_t)d.q_ord;
  if (zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr) == ZE_RESULT_SUCCESS && ng > 0) {
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data()) == ZE_RESULT_SUCCESS) {
      for (uint32_t i = 0; i < ng; ++i)
        if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
          r.ord = i;
          break;
        }
    }
  }
  SgFns::DevProps mp{(ze_structure_type_t)0x00020015, nullptr, 0, 0};
  ze_device_properties_t dp{};
  dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
  dp.pNext = &mp;
  const bool got = zeDeviceGetProperties(d.dev, &dp) == ZE_RESULT_SUCCESS;
  // Query preferred mutation flags; note some drivers omit bit 0 in properties yet accept next_id(1u).
  if (got && (mp.mutableCommandFlags & kSgMutAll) == kSgMutAll)
    r.pref_mut_flags = kSgMutAll;
  else if (got && (mp.mutableCommandFlags & 1u))
    r.pref_mut_flags = mp.mutableCommandFlags & kSgMutAll;
  else
    r.pref_mut_flags = kSgMutAll;  // probed/downgraded cleanly on first next_id if needed
  r.dev_ok = got;
  if (!r.dev_ok)
    zlog::eprintf("inferzero: ARC_SUBGRAPH_REPLAY on GPU %d: zeDeviceGetProperties failed; off\n", d.index);
  return r.dev_ok;
}

inline bool sg_begin(int slot_id) {
  if (!sg_mode()) return false;
  static const bool arg_cache = !(getenv("ARC_ARG_CACHE") && atoi(getenv("ARC_ARG_CACHE")) == 0);
  static const bool dbg_off = (getenv("ARC_ZE_SYNC_EACH") && atoi(getenv("ARC_ZE_SYNC_EACH")) != 0) ||
                              getenv("ARC_FAKE_OOM") != nullptr;
  if (!arg_cache || dbg_off || watch_ms > 0 || launch_dry.load(std::memory_order_relaxed)) return false;
  if (!sg_fns().ok) return false;
  Dev& d = D();
  SubgraphReplay* rp = d.sg.load(std::memory_order_acquire);
  if (!rp) {
    SubgraphReplay* fresh = new SubgraphReplay;
    if (d.sg.compare_exchange_strong(rp, fresh, std::memory_order_acq_rel)) rp = fresh;
    else delete fresh;
  }
  SubgraphReplay& r = *rp;
  int idle = 0;
  if (!r.state.compare_exchange_strong(idle, 1, std::memory_order_acq_rel)) return false;
  struct Unclaim {
    std::atomic<int>& s;
    bool keep = false;
    ~Unclaim() {
      if (!keep) s.store(0, std::memory_order_release);
    }
  } unclaim{r.state};

  if (r.off || !sg_dev_probe(d, r)) return false;
  sg_register_exit_stats();
  flush(d);  // flush any pending ARC_BATCH commands first
  if (r.stale.exchange(false, std::memory_order_acq_rel)) sg_drop_lists(d, r);
  r.slot_id = slot_id;
  r.seg_no = 0;
  r.step_rec = false;
  sg_clear_notes(r);
  r.owner.store(std::this_thread::get_id(), std::memory_order_release);
  unclaim.keep = true;
  r.state.store(2, std::memory_order_release);
  sg_active_tl = true;
  return true;
}

inline void sg_end(bool unwinding = false) {
  Dev& d = D();
  SubgraphReplay* rp = d.sg.load(std::memory_order_acquire);
  if (!rp || !rp->mine_active()) {
    sg_active_tl = false;
    return;
  }
  SubgraphReplay& r = *rp;
  if (unwinding) {
    sg_clear_notes(r);
  } else {
    sg_seg_end(d, r);
  }
  sg_active_tl = false;
  r.state.store(1, std::memory_order_release);
  struct Release {
    std::atomic<int>& s;
    ~Release() { s.store(0, std::memory_order_release); }
  } rel{r.state};
  if (r.stale.exchange(false, std::memory_order_acq_rel)) sg_drop_lists(d, r);
  if (!unwinding) {
    if (r.step_rec) {
      ++sg_stats.steps_recorded;
      ++r.recs_in_row;
    } else {
      ++sg_stats.steps_replayed;
      r.recs_in_row = 0;
    }
    // Auto-disable if 16 consecutive steps fail to stabilize (shapes never repeat).
    if (r.recs_in_row >= 16) {
      r.off = true;
      sg_drop_lists(d, r);
      zlog::eprintf("inferzero: ARC_SUBGRAPH_REPLAY disabled on GPU %d: 16 consecutive steps recorded new lists\n",
                    d.index);
    }
  }
}

struct SgScope {
  bool on;
  SgScope(bool want, int slot_id = 0) : on(want && sg_begin(slot_id)) {}
  ~SgScope() {
    if (!on) return;
    try {
      sg_end(std::uncaught_exceptions() > 0);
    } catch (...) {
      sg_active_tl = false;
    }
  }
  SgScope(const SgScope&) = delete;
  SgScope& operator=(const SgScope&) = delete;
};

// Temporarily pauses replay (flushing the static segment before the dynamic section, e.g., streamed MoE),
// then resumes recording/replaying for subsequent static segments in the same decode step.
struct SgPause {
  bool paused = false;
  explicit SgPause(bool want = true) {
    if (want && sg_active_tl) {
      sg_flush(D());
      sg_active_tl = false;
      paused = true;
    }
  }
  ~SgPause() {
    if (paused) sg_active_tl = true;
  }
  SgPause(const SgPause&) = delete;
  SgPause& operator=(const SgPause&) = delete;
};

}  // namespace zrt

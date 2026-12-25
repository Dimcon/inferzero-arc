// A part of class Engine (zero/engine.h), included inside the class body: the shared GEMM layer's calls, Phase 1
// (docs/design-shared-gemm.md 3.1 and step 1; docs/plan-2026-11-30.md item 4). The model files call linear (and, as
// their routes move, linear_gu, experts, linear_f32 and gemm_body) instead of naming a kernel's function. With
// ARC_GEMM_SHARED=1 a call is described as a GemmOp and run by gemm_run; off (the default) it calls today's function
// directly, as before.
// Both run today's code unchanged: the same functions, kernels, options and launches, so the results are bit for bit
// the same either way (checked per branch: golden hashes, gemm_check, the launch budget, split models on ARC_TP_SIM).
// ARC_GEMM_SHARED goes at Phase 4, when every route is the layer's own (design 6.0a point 2).
static bool gemm_shared() {
  static const bool on = getenv("ARC_GEMM_SHARED") && atoi(getenv("ARC_GEMM_SHARED")) != 0;
  return on;
}
// this engine's GPU kind (design 6.0a point 4's list): the hardware, by PCI device ID (zero/gemm/kind.h), not by the
// XMX switch or the driver's extensions (cl_.xmx is a filter on the XMX routes, not the kind)
gemm::Kind gemm_kind() const {
  return gemm::kind_of(zrt::pci_device_id(), zrt::integrated(), zrt::xehpc(), cl_.sg8);
}
const gemm::Catalog& gemm_catalog() const { return gemm::catalog(gemm_kind()); }
// This GPU's defaults from its kind's entry (zero/gemm/kind_defaults.h): the GEMV rules, the rows by thread count, the
// register file, the W8 tile's values. Once per engine (each GPU of a split its own), on the GEMVs' path, so not
// recomputed. The MoE-dependent default (the one-token GEMV's reads ahead) is gemv_pf_kind's, also once
mutable std::once_flag gd_once_;
mutable gemm::GpuDefaults gd_;
const gemm::GpuDefaults& gemm_defaults() const {
  std::call_once(gd_once_, [this] { gd_ = gemm::defaults_for(gemm_kind(), cl_.xmx, (int)zrt::hw_threads(), false); });
  return gd_;
}
// The prompt GEMMs' and the 2-8-row GEMVs' register file: 128 a thread by default where this is true, else 256
// (gemv_mt_grf256, xe2_gemm_grf; moved from zero/xe2/engine_xe2.h, 2026-12-05)
// (128 registers only where a register is 64 bytes: on a GPU with 8-lane sub-groups, 32-byte registers, ocloc shows
//  the XMX GEMM spilling with 128. The kinds with 16-lane sub-groups only, their entry's grf128: zero/gemm/kind_defaults.h.
//  Even there not every XMX form fits: xmx_fits128 below says which do; the others build at 256)
bool gemm_grf128() const {
  static const bool xmx_try = getenv("ARC_XMX_TRY") != nullptr;  // (read once: on the verification GEMVs' path)
  return xe2_ && (gemm_defaults().grf128 || xmx_try);
}
// Whether the 16-lane XMX prompt GEMM (gemm.cl -DXMX -DTP=8, with and without -DX2D) of a weight layout spills nothing
// at 128 registers on this GPU kind; tiles: the expert form (-DACT32 -DMOE_TILES, moe_gemm_grf). ocloc 26.40,
// 2026-12-09, scratch messages at 128 (none at 256 for any of them):
//   bmg-g21 / bmg-g31 / lnl-m: QTYPE 102 83-107, 102 -DACT32 144-156, 14 (Q6_K) 48-66, 100 36-61; the tiles 14 61,
//     100 36. A Pro B60's and a B580's drivers (26.40) printed the same forms spilling, 768-4,288 bytes a thread (#121,
//     #123), and their 27B prompt was faster with those kernels at 256: pp4096 2,015 -> 2,064 and 1,995 -> 2,032
//   ptl-h: only the tiles, 14 54 and 100 65
//   pvc (the Max): the B-series' forms, 102 96-146, 102 -DACT32 156-201, 14 25-62, 100 17-58; the tiles 14 101, 100 94
// Fit at 128 on all five: 8, 12, 13, 101, 103, 110, 111, and with -DACT32 14 and 100 too; the tiles 8 and 101 (the
// tiles of the layouts with mins are DP4a only). A layout not checked, or a kind not listed: false, so 256.
// But the B-series' Q8_0 tiles: a Pro B60's Windows driver (manoreken2, #121, .10.01, --spill-scan) spilled
// -DACT32 -DMOE_TILES -DQTYPE=8 -DXMX -DTP=8 4,544 bytes a thread at 128, while ocloc 26.40 bmg-g21 gives 0: at 256
// there since 2026-12-10 (the rebuild on spill already took it to 256 outside the scan)
bool xmx_fits128(int qtype, bool act32, bool tiles = false) const {
  const auto in = [qtype](std::initializer_list<int> l) { for (int u : l) if (u == qtype) return true; return false; };
  switch (gemm_kind()) {
    case gemm::Kind::Xe2HPG: case gemm::Kind::Xe2LPG: case gemm::Kind::Xe3LPG: case gemm::Kind::XeHPC:
      if (tiles) return gemm_kind() == gemm::Kind::Xe2HPG ? in({101}) : in({GGML_Q8_0, 101});
      if (gemm_kind() == gemm::Kind::Xe3LPG) return in({GGML_Q8_0, 12, 13, 14, 100, 101, 102, 103, 110, 111});
      return in({GGML_Q8_0, 12, 13, 101, 103, 110, 111}) || (act32 && in({14, 100}));
    default: return false;
  }
}
// the route of the product running now, set by the branches of today's code as the layer takes them over (gemm_op.h)
gemm::Route gemm_route_ = gemm::Route::None;
// A route for a scope of today's code (a branch of matmul1, a product gemm_run runs): gemm_route_ and the thread's
// spill record (zrt::gemm_form_route, zero/clrt.h: the kernels created inside are recorded under it), the outer
// route back at its end. Nothing with the switch off: the record and the route are the layer's alone
struct GemmRouteScope {
  Engine* e = nullptr;
  gemm::Route was = gemm::Route::None;
  const char *wk = nullptr, *wr = nullptr;
  GemmRouteScope(Engine& en, gemm::Route r) {
    if (!gemm_shared()) return;
    e = &en, was = en.gemm_route_, wk = zrt::gemm_form_kind, wr = zrt::gemm_form_route;
    en.gemm_route_ = r;
    zrt::gemm_form_kind = gemm::kind_name(en.gemm_kind());
    zrt::gemm_form_route = gemm::route_name(r);
  }
  ~GemmRouteScope() {
    if (!e) return;
    e->gemm_route_ = was;
    zrt::gemm_form_kind = wk;
    zrt::gemm_form_route = wr;
  }
  GemmRouteScope(const GemmRouteScope&) = delete;
  GemmRouteScope& operator=(const GemmRouteScope&) = delete;
};

// A dense layer's matrix: C[:, c_off..] (+)= x * w^T over Mp rows (today's matmul, its arguments unchanged)
void linear(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32,
            const std::source_location from = std::source_location::current()) {
  if (C == logits_) ++logits_gen_;  // (a head's rows: a compacted row's full one is read only while unchanged)
  if (!gemm_shared()) return matmul(name, w, Mp, C, ldc, c_off, acc, act32, from);
  gemm::GemmOp op;
  op.op = gemm::OpKind::Dense;
  op.name = name, op.w = &w, op.Mp = Mp, op.C = C, op.ldc = ldc, op.c_off = c_off, op.acc = acc, op.act32 = act32;
  op.from = &from;
  gemm_run(op);
}

// The FFN's gate and up in one launch where a form takes them (today's xw_gu_matmul for a prompt chunk, fused: gate's
// output and silu(gate) * up in C[:, 0..ldc); gemv_gu for one token: gate's rows at C, up's at C + gate's N). false:
// not taken, and the caller runs its two linear calls as before
bool linear_gu(const GpuWeight& g, const GpuWeight& u, int Mp, cl_mem C, int ldc, bool act32, bool fused,
               const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return fused ? xw_gu_matmul(g, u, Mp, C, ldc, act32) : gemv_gu(g, u, Mp, C, from);
  gemm::GemmOp op;
  op.op = gemm::OpKind::GateUp;
  op.name = "gemm_gate_up", op.w = &g, op.w2 = &u, op.Mp = Mp, op.C = C, op.ldc = ldc, op.act32 = act32, op.fused = fused;
  op.from = &from;
  return gemm_run(op);
}

// The products whose code Phase 1 does not split into a GemmOp's fields yet: one MoE part over its tiles (experts) and
// the f32 / bf16 products (linear_f32). The caller passes today's code as fn and the branch it takes as route; fn runs
// as it is, off or on. On, it runs inside gemm_run, which notes the route first (its catalog check, ARC_GEMM_PLAN)
template <class Fn>
void gemm_body(gemm::OpKind k, const char* name, gemm::Route route, Fn&& fn,
               const std::source_location from = std::source_location::current(), const gemm::Plan* plan = nullptr) {
  if (!gemm_shared()) {
    fn();
    return;
  }
  using F = std::remove_reference_t<Fn>;
  gemm::GemmOp op;
  op.op = k, op.name = name, op.route = route, op.from = &from, op.plan = plan;
  op.body = [](void* c) { (*static_cast<F*>(c))(); };
  op.ctx = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
  gemm_run(op);
}
// (the CPU's share of the experts, ExpertCpu: no plan of the strategy's)
template <class Fn>
void experts(const char* name, gemm::Route route, Fn&& fn,
             const std::source_location from = std::source_location::current()) {
  gemm_body(gemm::OpKind::Experts, name, route, std::forward<Fn>(fn), from);
}
// (a MoE layer's gate / up or down on the route plan_experts chose: zero/gemm/strategies/expert.h; fn runs it)
template <class Fn>
void experts(const char* name, const gemm::Plan& plan, gemm::Route route, Fn&& fn,
             const std::source_location from = std::source_location::current()) {
  gemm_body(gemm::OpKind::Experts, name, route, std::forward<Fn>(fn), from, &plan);
}
// (a product whose code is still a body: Gemma 4's router, Inkling's controllers, DSpark's; the ones on the f32
//  strategy pass a gemm::F32In instead, zero/gemm/strategies/f32.h)
template <class Fn>
  requires std::is_invocable_v<Fn&>
void linear_f32(const char* name, Fn&& fn, const std::source_location from = std::source_location::current()) {
  gemm_body(gemm::OpKind::F32, name, gemm::Route::F32, std::forward<Fn>(fn), from);
}

// Runs one product with today's code for its kind; false: a GateUp form not taken (linear_gu)
bool gemm_run(const gemm::GemmOp& op) {
  if (plan_on() && !gemm_said_) {  // (ARC_GEMM_PLAN=1: once an engine, the layer's GPU kind and its catalog)
    gemm_said_ = true;
    const gemm::Catalog& c = gemm_catalog();
    std::string r;
    for (int i = 0; i < c.n; ++i) r += (i ? ", " : "") + std::string(gemm::route_name(c.entries[i].route));
    LOG_INF("gemm-layer: on (ARC_GEMM_SHARED=1), GPU kind %s, catalog: %s\n", gemm::kind_name(c.kind), r.c_str());
  }
  switch (op.op) {
    case gemm::OpKind::Dense:
      matmul(op.name, *op.w, op.Mp, op.C, op.ldc, op.c_off, op.acc, op.act32, *op.from);
      return true;
    case gemm::OpKind::GateUp: {
      const gemm::Route r = op.fused ? gemm::Route::XwGu : gemm::Route::GemvGu;
      bool taken;
      {
        const GemmRouteScope rs(*this, r);
        taken = op.fused ? xw_gu_matmul(*op.w, *op.w2, op.Mp, op.C, op.ldc, op.act32)
                         : gemv_gu(*op.w, *op.w2, op.Mp, op.C, *op.from);
      }
      // (only a form that ran is a plan: one not taken leaves the caller's two linear calls, planned themselves)
      if (taken) gemm_check_plan(op.op, {r, gemm::shape_of(cur_T_), op.fused ? "prompt chunk, fused" : "one token"}, op.name, op.w);
      return taken;
    }
    case gemm::OpKind::F32:
      if (op.f32) {  // (on the f32 strategy: planned and run there, zero/gemm/strategies/f32.h)
        run_f32(op.name, *op.f32);
        return true;
      }
      [[fallthrough]];
    case gemm::OpKind::Experts:
    case gemm::OpKind::F16: {
      // (the route is the branch of today's code the caller took: the f32 / f16 products' own; the experts' from
      //  their plan, plan_experts, whose values the check line shows)
      if (op.plan && plan_on()) {
        gemm::Plan p = *op.plan;
        p.route = op.route;
        gemm_check_plan(op.op, p, op.name, nullptr);
      } else if (!op.plan) {
        gemm_check_plan(op.op, {op.route, gemm::shape_of(cur_T_), "the caller's branch"}, op.name, nullptr);
      }
      const GemmRouteScope rs(*this, op.route);
      op.body(op.ctx);
      return true;
    }
    default:
      throw std::logic_error(std::string("gemm_run: ") + op.name + ": this product's kind is not on the layer yet");
  }
}
bool gemm_said_ = false;

// ---- Phase 2's first part (docs/design-shared-gemm.md 3.5; docs/design-qwen4.md section 2 item 1): the planner, the
// catalog's selectors, and the check that every product runs through the layer.
// The planner's pick for a dense matrix: the route today's matmul1 takes, by the same tests in the same order (one
// token: the GEMV; 2-8 rows: the many-row GEMV; a chunk: H8 where h8_takes, else the W8 tile, which takes the f16
// GEMM inside where x16_ is on). matmul1 runs the pick with the layer off and on, so both are bit for bit as before.
// No cache of the pick: the tests are a few compares, as today's branches were; the one-token GEMV's values and kernels
// stay cached on the weight (g1rows, g1k) as before.
// Phase 2's second part: the route's parameters too (gemm::GemvParams / GemvMtParams / TileParams), by today's rules
// moved here from the route functions unchanged (acc: the product's epilogue, 2 the fused SwiGLU). H8 keeps its own
// (h8_matmul), the f16 GEMM its own (x16_matmul)
gemm::Plan plan_dense(const GpuWeight& w, int Mp, int acc, bool act32) const {
  gemm::Plan p;
  p.shape = gemm::shape_of(cur_T_);
  // (a matrix in host memory the CPU computes, ARC_HOST_CPU=1: picked first, as mm_gemv tried it first, and before
  //  plan_gemv, which keeps its values on the weight: a product the CPU takes chooses and stores nothing)
  if (cur_T_ == 1 && act32 && host_cpu_takes(w, acc)) {
    p.route = gemm::Route::HostCpuGemv, p.why = "a matrix in host memory, ARC_HOST_CPU";
  } else if (cur_T_ == 1) {
    p.route = gemm::Route::Gemv, p.why = "one token";
    plan_gemv(w, p.gemv);
  } else if (cur_T_ > 1 && cur_T_ <= 16) {
    p.route = gemm::Route::GemvMt, p.why = "2-16 rows";
    plan_gemv_mt(w, acc, p.mt);
  } else if (h8_takes(w, Mp)) {
    p.route = gemm::Route::H8, p.why = "h8_takes";
  } else {
    p.route = gemm::Route::Tile;
    p.why = x16_ ? "the W8 tile (x16_ on: the f16 GEMM where it takes the shape)" : "the W8 tile";
    plan_tile(w, Mp, acc, p.tile);
  }
  return p;
}
// The layer's check mode, ARC_GEMM_SHARED=1 with ARC_GEMM_PLAN=1: the pick must have an entry of its route in this GPU
// kind's catalog whose selector covers the product's kind and shape class, or the catalog is missing a branch of
// today's code (said once per route and class; the product runs as it is); each distinct plan printed once, with its
// entry. Nothing with the plan log off, so a speed A/B of the layer measures the layer, not its checks
void gemm_check_plan(gemm::OpKind op, const gemm::Plan& p, const char* name, const GpuWeight* w) {
  if (!plan_on() || !gemm_shared()) return;
  const gemm::Entry* e = gemm_catalog().find(p.route, op, p.shape);
  const int bit = (int)p.route * 4 + (p.shape == gemm::T1 ? 0 : p.shape == gemm::T2_8 ? 1 : p.shape == gemm::T9_255 ? 2 : 3);
  if (!e && !(gemm_missing_bits_[bit / 64] >> (bit % 64) & 1)) {
    gemm_missing_bits_[bit / 64] |= 1ull << (bit % 64);
    LOG_WRN("gemm-layer: route %s for %s rows (%s) is not in GPU kind %s's catalog\n", gemm::route_name(p.route),
            gemm::shape_name(p.shape), name, gemm::kind_name(gemm_kind()));
  }
  const std::string par = plan_params_text(p);
  const std::string key = std::string(name) + "|" + (w ? ggml_type_name(w->type) : "-") + "|" + gemm::route_name(p.route) +
                          "|" + gemm::shape_name(p.shape) + "|" + par;
  if (!gemm_plans_.insert(key).second) return;
  LOG_INF("gemm-layer plan: %s | %s | T %s -> %s (%s) | %s | entry: %s\n", name, w ? ggml_type_name(w->type) : "-",
          gemm::shape_name(p.shape), gemm::route_name(p.route), p.why, par.c_str(), e ? e->kernels : "none");
}
// (the route's parameters, ARC_GEMM_PLAN's line)
static std::string plan_params_text(const gemm::Plan& p) {
  char b[160];
  switch (p.route) {
    case gemm::Route::Gemv:
      snprintf(b, sizeof b, "%s rows %d (split-K %d x %d) pf %d%s%s%s", p.gemv.vk ? "gemv_v" : "gemv", p.gemv.rows,
               p.gemv.split, p.gemv.srows, p.gemv.pf, p.gemv.fused ? " Q2F" : "", p.gemv.grf256 ? " grf256" : "",
               p.gemv.gdn_conv ? " gdn-conv epilogue" : "");
      return b;
    case gemm::Route::GemvMt:
      snprintf(b, sizeof b, "%s rows %d tb %d%s%s", p.mt.vk ? "gemv_mt_v" : "gemv_mt", p.mt.rows, p.mt.tb,
               p.mt.fused ? " Q2F" : "", p.mt.grf256 ? " grf256" : "");
      return b;
    case gemm::Route::Tile:
      snprintf(b, sizeof b, "form %d tm %d cg %d splits %d wgy %d rgroup %d", p.tile.form, p.tile.tm, p.tile.cg,
               p.tile.splits, p.tile.wgy, p.tile.rgroup);
      return b;
    case gemm::Route::F32:  // (a product on the f32 strategy; a body's plan has no form: "-")
      if (!p.why || !p.why[0] || strcmp(p.why, "the caller's branch") == 0) return "-";
      if (p.f32.form == 1) snprintf(b, sizeof b, "hc_gemm_f32 rows %d nb %d", p.f32.rows, p.f32.nb);
      else snprintf(b, sizeof b, "gemv_bf16 rt %d tt %d", p.f32.rt, p.f32.tt);
      return b;
    case gemm::Route::ExpertSmall:  // (a planned expert route: plan_experts' values; ExpertCpu has none)
    case gemm::Route::ExpertTile:
    case gemm::Route::ExpertRg:
    case gemm::Route::ExpertGemm: {
      if (!p.why || strcmp(p.why, "plan_experts") != 0) return "-";
      const gemm::ExpertParams& x = p.ex;
      if (p.route == gemm::Route::ExpertRg)
        snprintf(b, sizeof b, "tm %d ny %d%s%s%s%s", x.tm, x.rg_ny, x.rgx ? " rgx" : "",
                 x.q2g ? " two-pass" : "", x.rg_imul ? " imul" : "",
                 x.rg_tm != 16 ? (x.rg_tm == 32 ? " xmx-tm 32" : " xmx-tm 64") : "");  // (ARC_MOE_RG_TM)
      else if (p.route == gemm::Route::ExpertGemm) {
        // (moe_gemm takes the planned CG only for a matrix whose rows it divides: N % (16 x CG) == 0, else CG 1; the
        //  line says so rather than print a CG a matrix may not run, the Researcher's review)
        char cgs[48];
        if (x.cg > 1) snprintf(cgs, sizeof cgs, "cg %d (1 where N %% %d)", x.cg, 16 * x.cg);
        else snprintf(cgs, sizeof cgs, "cg 1");
        snprintf(b, sizeof b, "%s wy %d%s%s", cgs, x.wy, x.ink_g ? " inkling" : "", x.nv_fold ? " nv-fold" : "");
      }
      else
        snprintf(b, sizeof b, "tm %d rows gu %d dn %d%s%s%s%s%s grf gu %d dn %d", x.tm, x.gu_rows, x.dn_rows,
                 x.gu_rl > 1 || x.dn_rl > 1 ? (" rl " + std::to_string(x.gu_rl) + "/" + std::to_string(x.dn_rl)).c_str() : "",
                 x.asct ? " asct" : "", x.gu2 ? " gu2" : "", x.q2f ? " Q2F" : "", x.down_tile ? " down-tile" : "",
                 x.gu_grf256 ? 256 : 128, x.dn_grf256 ? 256 : 128);
      return b;
    }
    default: return "-";
  }
}
uint64_t gemm_missing_bits_[2] = {0, 0};  // ((route, shape class) pairs said missing: Route::Count x 4 bits)
std::set<std::string> gemm_plans_;        // (the plans ARC_GEMM_PLAN printed, this engine's)
// The products that ran outside the layer (the check mode: ARC_GEMM_SHARED=1 with ARC_GEMM_PLAN=1): a product kernel (a GEMV, GEMM, expert or f32 / f16
// product, or a W8 decode for one) launched in a forward pass with no route set, so no linear / experts / linear_f32
// call around it. Said once per kernel and role; the goal is none, for every model (Qwen4 first)
static bool gemm_product_kernel(const std::string& k) {
  for (const char* p : {"gemv", "gemm", "moe_gateup", "moe_down", "moe_rg", "hc_gemm_f32", "ink_mm_f32", "vit_gemm_f16",
                        "decode_w8"})
    if (k.rfind(p, 0) == 0) return true;
  return false;
}
void gemm_note_outside(const char* role, cl_kernel k) {
  if (!plan_fwd_ || !k || gemm_route_ != gemm::Route::None || !gemm_product_kernel(k->name)) return;
  if (!gemm_outside_.insert(std::string(role) + "|" + k->name).second) return;
  LOG_WRN("gemm-layer: %s (kernel %s) ran outside the layer: no linear / experts / linear_f32 call around it\n", role,
          k->name.c_str());
}
std::set<std::string> gemm_outside_;

#include "strategies/gemv.h"  // (the GEMV strategies: one token, 2-8 rows, gate + up; zero/gemm/strategies/)
#include "strategies/tile.h"  // (the W8 tile strategy of prompt chunks)
#include "strategies/f32.h"  // (the f32 / BF16 strategy: f32_small)
#include "strategies/expert.h"  // (the expert strategy: a MoE layer's routes, tiles and kernels; ExpertTiles)
#include "strategies/attn.h"  // (the attention strategy: the Qwen models' attention plan, ARC_ATTN_PLAN)

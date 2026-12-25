// A part of class Engine (zero/engine.h), included by zero/gemm/layer.h: the expert strategy of the shared GEMM layer
// (design-qwen4 item 3, ExpertTiles; docs/design-shared-gemm.md 3.3). A MoE layer's experts over one chunk are planned
// once by plan_experts (the routes of gate / up and of the down projection, the per-tile kernels' tiles and rows, the
// register files, moe_rg's and moe_gemm's launch shapes), with the rules layer_moe (zero/engine_moe.h) had inline,
// unchanged; the route functions below only read the plan:
//  - ExpertSmall: the per-tile kernels of the standard experts (decode_moe.cl moe_gateup_q / moe_down_q),
//    mm_expert_small_gu / mm_expert_small_dn;
//  - ExpertTile: the GSQ experts' per-tile kernels (moe.cl moe_gateup / moe_down), mm_expert_tile_gu / _dn;
//  - ExpertRg: moe_rg, the int8 GEMM decoding the raw rows in registers (+ its XMX form, zero/xe2/engine_moe_xw.h);
//  - ExpertGemm: moe_gemm, decode_w8 then the GEMM over the slot tiles (gemm.cl / gemm_x8.cl -DMOE_TILES).
// The CPU's share (ExpertCpu, zero/cpu/engine_xcpu.h) and the routing (moe_route / moe_scan / moe_scatter) stay in
// layer_moe. Each GPU kind's defaults are its entry's (zero/gemm/kind_defaults.h: rows a sub-group, moe_gemm's column
// groups and register file); a switch set by hand still wins, as before.

// Spec 0003 Track A toggles (zero weight error, zero extra disk):
// - ARC_MOE_T1_KQ=1 (default ON on BMG-G21: +3.9% decode med_step in exp-006, KL 0.00482 PASS).
// - ARC_MOE_MSUM / ARC_MOE_RG_SLM_KQ / ARC_MOE_Q2A_KQ / ARC_MOE_Q6K_XMX default OFF (regressed prefill in
//   exp-001..005,012; opt-in via individual env vars or ARC_MOE_XMX_OPT=1).
static bool moe_xmx_opt_base() {
  static const int e = getenv("ARC_MOE_XMX_OPT") ? (atoi(getenv("ARC_MOE_XMX_OPT")) != 0 ? 1 : 0) : -1;
  return e == 1;
}
static bool moe_msum_on() {
  static const int e = getenv("ARC_MOE_MSUM") ? (atoi(getenv("ARC_MOE_MSUM")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : moe_xmx_opt_base();
}
static bool moe_rg_slm_kq_on() {
  static const int e = getenv("ARC_MOE_RG_SLM_KQ") ? (atoi(getenv("ARC_MOE_RG_SLM_KQ")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : moe_xmx_opt_base();
}
static bool moe_q2a_kq_on() {
  static const int e = getenv("ARC_MOE_Q2A_KQ") ? (atoi(getenv("ARC_MOE_Q2A_KQ")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : moe_xmx_opt_base();
}
static bool moe_q6k_xmx_on() {
  static const int e = getenv("ARC_MOE_Q6K_XMX") ? (atoi(getenv("ARC_MOE_Q6K_XMX")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : moe_xmx_opt_base();
}
static bool moe_t1_kq_on() {
  static const int e = getenv("ARC_MOE_T1_KQ") ? (atoi(getenv("ARC_MOE_T1_KQ")) != 0 ? 1 : 0) : -1;
  static const int m = getenv("ARC_MOE_XMX_OPT") ? (atoi(getenv("ARC_MOE_XMX_OPT")) != 0 ? 1 : 0) : -1;
  return e >= 0 ? e == 1 : (m >= 0 ? m == 1 : zrt::bmg_g21());
}

// Whether precise mode's one-token tile of an expert type (moe_gateup_q / moe_down_q -DQ2F -DTM=1, their kind's rows)
// spills nothing at 128 registers on this GPU kind: ocloc 26.40, 2026-12-08, with and without -DXCACHE and with -DHLD,
// 0 scratch messages for these types; the others spilled (gate / up Q2_K / Q3_K / Q4_K / Q5_K / IQ3_S 3-41 on
// arl-h / dg2-g10, Q6_K too on mtl-h, 30-70 there; down Q8_0 / Q3_K-Q6_K / IQ3_XXS / IQ3_S 2-55 on arl-h / dg2-g10,
// 6-84 on mtl-h; none on bmg-g21 / bmg-g31 / lnl-m / ptl-h for the twelve types checked). Types not checked: false.
bool q2f_t1_fits128(uint32_t t, bool down) const {
  const auto in = [t](std::initializer_list<uint32_t> l) { for (uint32_t u : l) if (u == t) return true; return false; };
  switch (gemm_kind()) {
    case gemm::Kind::Xe2LPG: case gemm::Kind::Xe3LPG: case gemm::Kind::Xe2HPG:
      return in({GGML_Q4_0, GGML_Q5_0, GGML_Q5_0X, GGML_Q6_0, GGML_Q8_0, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K,
                 GGML_Q6_K, GGML_IQ2_XXS, GGML_IQ3_XXS, GGML_IQ4_NL, GGML_IQ3_S, GGML_IQ4_XS});
    case gemm::Kind::XeLPGPlus: case gemm::Kind::XeHPG:
      return down ? in({GGML_Q4_0, GGML_Q2_K, GGML_IQ2_XXS, GGML_IQ4_NL, GGML_IQ4_XS})
                  : in({GGML_Q4_0, GGML_Q8_0, GGML_Q6_K, GGML_IQ2_XXS, GGML_IQ3_XXS, GGML_IQ4_NL, GGML_IQ4_XS});
    case gemm::Kind::XeLPG:
      return down ? in({GGML_Q4_0, GGML_IQ2_XXS, GGML_IQ4_NL, GGML_IQ4_XS})
                  : in({GGML_Q4_0, GGML_Q8_0, GGML_IQ2_XXS, GGML_IQ3_XXS, GGML_IQ4_NL, GGML_IQ4_XS});
    default: return false;  // (Xe-LP: one register file; the others not checked)
  }
}
// The one-token MoE layer's keys (zero/gemm/moe_plan.h, plan-b60-generation step 2): one plan an engine, from its GPU
// kind and the switches (a split model's GPUs may be of different kinds); the lines said once a process (ARC_MOE_PLAN
// with its notes, the alias, the plan with ARC_GEMM_PLAN=1)
mutable std::once_flag moe_plan_once_;
mutable gemm::MoePlan moe_plan_;
const gemm::MoePlan& moe_plan() const {
  std::call_once(moe_plan_once_, [&] {
    const gemm::MoeEnv env = gemm::moe_env_read();
    std::string notes;
    moe_plan_ = gemm::plan_moe(gemm_kind(), env, &notes);
    static std::once_flag said;
    std::call_once(said, [&] {
      static const bool plan_on = getenv("ARC_GEMM_PLAN") && atoi(getenv("ARC_GEMM_PLAN")) != 0;
      if (!env.plan.empty())
        zlog::eprintf("inferzero: ARC_MOE_PLAN=%s%s%s\n", env.plan.c_str(), notes.empty() ? "" : ": ", notes.c_str());
      if (env.dn_qin >= 0) zlog::eprintf("inferzero: ARC_MOE_DN_QIN is an alias of ARC_MOE_PLAN's key qin=\n");
      if (plan_on) zlog::eprintf("inferzero: MoE plan: %s\n", gemm::moe_plan_text(moe_plan_).c_str());
    });
  });
  return moe_plan_;
}
// A key asked for that a layer's form does not take: one line a reason a process (ARC_GEMM_PLAN's readers and owners'
// logs see what ran)
void moe_plan_skip(const std::string& what) const {
  static std::mutex mu;
  static std::vector<std::string> said;
  std::lock_guard<std::mutex> lock(mu);
  if (std::find(said.begin(), said.end(), what) != said.end()) return;
  said.push_back(what);
  zlog::eprintf("inferzero: MoE plan: %s\n", what.c_str());
}
// The plan of a MoE layer's experts over a chunk of T rows: today's rules, in today's order, with the lines they said
gemm::Plan plan_experts(const Layer& L, int T) {
  gemm::Plan p;
  p.shape = gemm::shape_of(T);
  p.why = "plan_experts";
  gemm::ExpertParams& x = p.ex;
  const gemm::GpuDefaults& gd = gemm_defaults();
  const int F = hp.n_ff_exp, NU = hp.n_expert_used;
  const int Fp = hp.n_ff_exp_pad;  // (the experts' h rows and down input width: Flash Next 640 padded to 768)
  const bool g4 = hp.gemma;        // (Gemma 4: no shared expert; the router's input norm of its own, scaled experts)
  static const int tm_std = getenv("ARC_MOE_TM") ? std::max(1, atoi(getenv("ARC_MOE_TM"))) : 16;  // (standard experts: slots per decoded weight; 2048-token prompt: TM 8 416, 16 473, 32 423, 64 187 tok/s)
  // (Gemma 4, two passes: prompt chunks through the T > 1 routing and moe_rg, whose two passes it runs; generation
  //  and verification (T <= 8) through the per-tile kernels with both passes fused, -DQ2F, as plain decoding)
  static const int rg_min0 = getenv("ARC_MOE_RG_MIN") ? atoi(getenv("ARC_MOE_RG_MIN")) : 320;
  // (fused two-pass tiles hold twice the sums: as many slots as the tokens (an expert gets at most T, here <= 8);
  //  TM 16 spilled 4 KB per thread in verification. Each slot's terms are the same at any TM: bit-identical)
  // (2..8 rows, a batched step or a verification pass: tiles of 2 / 4 / 8 slots, as many as an expert can get; TM 16
  //  ran mostly empty rows: Flash Next 2 slots gate / up 34.8 -> 29.1 ms per step. ARC_MOE_TM_SMALL=n: TM n, 0: TM 16)
  // (audit 2026-11-12 #8: only the tile sizes the kernels were written and measured for; another value is ignored)
  static const int tm_small = [] {
    if (!getenv("ARC_MOE_TM_SMALL")) return -1;
    const int v = atoi(getenv("ARC_MOE_TM_SMALL"));
    if (v == 0 || v == 1 || v == 2 || v == 4 || v == 8 || v == 16) return v;
    zlog::eprintf("inferzero: ARC_MOE_TM_SMALL=%d ignored (0, 1, 2, 4, 8 or 16)\n", v);
    return -1;
  }();
  const int tm_dec = tm_small < 0 ? (T <= 2 ? 2 : T <= 4 ? 4 : 8) : tm_small > 0 ? tm_small : tm_std;
  // (two passes: Gemma 4, Flash Next's precise mode; layers whose expert types moe_rg lacks per tile at every size.
  //  Audit 2026-11-18: only when the engine runs two passes (ARC_G4_ONE=1 leaves q2mm_ off and no residual is
  //  written), and fused per tile wherever moe_rg would not take the experts (its TM 16 and F % 64), which ran one
  //  pass silently)
  const bool q2on = q2_ && q2mm_ && !(T > 16 && ov_1pass_moe_on());
  const bool rg_fits = (T <= 16 ? tm_dec : tm_std) == 16 && F % 64 == 0;
  x.q2f = q2on && hp.moe_std && ((T <= 16 && T < rg_min0) || !moe_rg_layer_ok(L) || !rg_fits);
  x.q2g = q2on && !x.q2f;
  const bool q2f = x.q2f, q2g = x.q2g;
  const int tm = T == 1 && !q2g ? 1 : q2f ? (T <= 4 ? 4 : 8) : hp.moe_std ? (T <= 16 ? tm_dec : tm_std) : 16, n = T * NU;
  x.tm = tm, x.n = n;
  // the tile count is only known on the GPU: launch for the most tiles possible (extra work-groups exit). A tile holds
  // at least one slot, so never more than the slots: 4 rows of 8 experts 32, not 40 (2026-12-12)
  const auto most_tiles = [&](int t) {
    return std::min((size_t)n, (size_t)(n + t - 1) / t + std::min(n, hp.n_expert));
  };
  x.max_tiles = most_tiles(tm);
  // (rows per sub-group: the kind's entry, zero/gemm/kind_defaults.h (a Data Center GPU Max 4 and 8); the down
  //  projection's 512-wide rows: 4 per sub-group in generation, 5.1 -> 4.0 ms per token, 1 for prompts)
  static const int gr_gu_e = getenv("ARC_MOE_GR_GU") ? std::clamp(atoi(getenv("ARC_MOE_GR_GU")), 1, 8) : 0,
                   gr_dn_e = getenv("ARC_MOE_GR_DN") ? std::clamp(atoi(getenv("ARC_MOE_GR_DN")), 1, 8) : 0;
  // (2..8 rows: 4 rows per sub-group too, Flash Next 2 slots down 27.5 -> 20.7 ms per step; ARC_MOE_GR_DN_S=n)
  static const int gr_dn_s = getenv("ARC_MOE_GR_DN_S") ? std::clamp(atoi(getenv("ARC_MOE_GR_DN_S")), 1, 8) : 4;
  // (the HC models' one token in two passes, the precise mode: the kind's own rows, GpuDefaults::moe_hc_gr_gu_2p)
  const bool hc1 = hp.hc && tm == 1;
  x.gu_rows = gr_gu_e ? gr_gu_e : hc1 && q2_ && gd.moe_hc_gr_gu_2p ? gd.moe_hc_gr_gu_2p : gd.moe_gr_gu;
  const int gr_dn = gr_dn_e ? gr_dn_e : gd.moe_gr_dn;
  x.dn_rows = T == 1 ? gr_dn : T <= 16 ? gr_dn_s : 1;
  // (one token: R groups of those rows a sub-group in turn, so a work-group stages its decode tables once for R times
  //  the rows; bit-identical. Qwen3.6 35B on the 125H, moe_bench, 40 layers: gate / up R 1 / 2 / 4 / 8 151 / 141 / 140
  //  / 200 us, down (4 rows) R 1 / 2 / 4 97 / 93 / 91 us. ARC_MOE_RL_GU / ARC_MOE_RL_DN = 1..8)
  static const int rl_gu_e = getenv("ARC_MOE_RL_GU") ? std::clamp(atoi(getenv("ARC_MOE_RL_GU")), 1, 8) : 0,
                   rl_dn_e = getenv("ARC_MOE_RL_DN") ? std::clamp(atoi(getenv("ARC_MOE_RL_DN")), 1, 8) : 0;
  // (the HC models' own where the kind sets them: GpuDefaults::moe_hc_rl_gu_1p (one pass, the fast mode) and
  //  moe_hc_rl_dn). The gate / up one for every type on the cards whose thread count its smaller grid still fills
  //  (moe_hc_rl_gu_any: 1,280 threads or fewer, the numbers there); on a larger one (a B70) only where gate and up
  //  both stage a codebook (moe_stage's GRID_OFF: the IQ1 / IQ2 / IQ3 types, unmeasured there): the other types
  //  measured slower with it, a B70's UD-Q4_K_XL tg128 100.4 -> 94.5 tok/s (#122). ARC_MOE_RL_GU=n for any type)
  const auto codebook = [](uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S ||
           t == GGML_IQ3_XXS || t == GGML_IQ3_S;
  };
  const bool rl_gu_type = gd.moe_hc_rl_gu_any || (codebook(L.ex_type[0]) && codebook(L.ex_type[1]));
  const int rl_gu_d = hc1 && !q2_ && gd.moe_hc_rl_gu_1p && rl_gu_type ? gd.moe_hc_rl_gu_1p : gd.moe_rl_gu;
  const int rl_dn_d = hc1 && gd.moe_hc_rl_dn ? gd.moe_hc_rl_dn : gd.moe_rl_dn;
  x.gu_rl = tm == 1 ? (rl_gu_e ? rl_gu_e : rl_gu_d) : 1;
  // (not NVFP4's down rows: Inkling's form (-DFV) spilled 32 bytes a thread on Meteor Lake with R 4, ocloc 26.40)
  x.dn_rl = tm == 1 && L.ex_type[2] != GGML_NVFP4 ? (rl_dn_e ? rl_dn_e : rl_dn_d) : 1;
  // (a launch over part of the token's experts, ExpertParams::gu_rows_part: the kind's plain forms. Andr010's B580
  //  (#123), Qwen4 GSQ IQ3_S precise through the expert cache, .05's moe_hc_* in those launches too: moe_down 335 ms
  //  with the split, 277 with ARC_XSPLIT=0, tg256 37.1 / 57.2 tok/s; the split's launches of 1-7 experts ran a
  //  quarter of the sub-groups with R 4)
  x.gu_rows_part = gr_gu_e ? gr_gu_e : gd.moe_gr_gu;
  x.gu_rl_part = tm == 1 ? (rl_gu_e ? rl_gu_e : gd.moe_rl_gu) : 1;
  x.dn_rl_part = tm == 1 && L.ex_type[2] != GGML_NVFP4 ? (rl_dn_e ? rl_dn_e : gd.moe_rl_dn) : 1;
  // standard experts, chunks of >= gemm_min tokens: decode + int8 GEMM (moe_gemm). Decoding all experts costs ~1 s
  // per chunk, so shorter chunks keep the per-tile kernels (Qwen3.6 35B: 1024 tokens 499 vs 490 tok/s, 2048 tokens
  // 476 -> 642 tok/s; 512: 450 vs 310)
  static const int gemm_min = getenv("ARC_MOE_GEMM_MIN") ? atoi(getenv("ARC_MOE_GEMM_MIN")) : 1152;
  // prompt chunks of rg_min .. rg_max tokens: moe_rg, the int8 GEMM on the raw expert rows (the results of decode +
  // GEMM, bit for bit, so a prompt's logits no longer depend on its chunk size there, without the decode pass).
  // Qwen3.6 35B: 384 / 512 / 768 / 1024 / 1152 tokens 412 -> 424, 440 -> 459, 449 -> 511, 486 -> 520, 529 -> 548
  // tok/s; 256 tokens: 369 vs 359 with the per-tile kernels, 1536: 595 vs 565 with decode + GEMM (each expert's rows
  // are decoded once per 16-token tile here, once per chunk there).
  static const int rg_min = getenv("ARC_MOE_RG_MIN") ? atoi(getenv("ARC_MOE_RG_MIN")) : 320,
                   rg_max = getenv("ARC_MOE_RG_MAX") ? atoi(getenv("ARC_MOE_RG_MAX")) : 1280;
  // Without decode + GEMM (Flash Next: F padded) only the down projection takes moe_rg, at every chunk size from
  // rg_min: Flash Next, 8K prompt in 2048-token chunks: down 13.8 -> 6.2 s GPU time, 145 -> 165 tok/s, and KL to the
  // CPU reference 0.0221 -> 0.0191 (337 tokens; max 0.96 -> 0.27); its gate / up stay per tile (15.4 vs 13.7 s, KL
  // 0.0230 with both).
  // (multi-GPU: not decode + GEMM, which decodes every expert of the layer, the other GPUs' too)
  // (DeepSeek-V4.1: the per-tile kernels only, which have its clamped SwiGLU)
  const bool gemm_ok = moe_group_ > 0 && Fp == F && moe_gemm_layer_ok(L) && !tp_moe() && !hp.ds41;
  const bool rg_ok = hp.moe_std && tm == 16 && (T >= rg_min || q2g) && F % 64 == 0 && moe_rg_layer_ok(L) && !hp.ds41;
  // (Gemma 4 26B-A4B, F 704 padded to 768: no decode + GEMM, so gate / up take moe_rg at every chunk size from
  //  rg_min as the down projection does; ARC_G4_RG_GU=0: per tile)
  static const bool g4_rg_gu = !getenv("ARC_G4_RG_GU") || atoi(getenv("ARC_G4_RG_GU")) != 0;
  // (multi-GPU: no decode + GEMM, so gate / up take moe_rg at every chunk size from rg_min, as the down projection
  //  already did, instead of the per-tile kernel; ARC_TP_RG_GU=0: per tile as before)
  static const bool tp_rg_gu = !getenv("ARC_TP_RG_GU") || atoi(getenv("ARC_TP_RG_GU")) != 0;
  // (two passes: every prompt chunk through moe_rg, which runs both; decode + GEMM has one)
  // (Flash Next's gate / up stay per tile: through moe_rg they took 8.6 s of a 4K prompt against 6.3 s, 174 against
  //  189 tok/s, 2026-11-05)
  // (ARC_MOE_RG_XMX, zero/xe2/engine_moe_xw.h, the plan's X1: moe_rg instead of decode + GEMM, whose results it gives
  //  bit for bit, at every chunk of rg_min tokens or more; its 32-scale types on XMX. Only where decode + GEMM ran:
  //  Flash Next's gate / up through moe_rg are not the per-tile kernel's results (KL 0.0181 against the default, 2 x
  //  2,048 tokens, 2026-11-17), so they stay per tile (or ARC_MOE_GEMM_PAD); its down projection, on moe_rg already,
  //  takes the XMX form as it is)
  const bool rgx = rg_ok && gemm_ok && rgx_layer(L);
  x.rgx = rgx;
  // (ARC_MOE_Q2_GEMM=1 / 0, else the kind's gemm::GpuDefaults::moe_q2_gemm, 2026-12-08: a two-pass model's (Qwen4's
  //  precise mode) chunks of gemm_min+ tokens through decode + GEMM like a one-pass model's, each group of experts
  //  decoded once and its GEMM run on the values, then on their residual, added (moe_gemm). Not where moe_rg is on XMX.
  //  Gate / up only, and only types decode_w8 gives exactly: a Q2_K / Q4_K / Q5_K part (w8_requant: requantized to W8
  //  there, moe_gemm's tiles have no min term) stays on moe_rg, which reads its mins. Qwen4 UD-IQ4_XS on the laptop's
  //  125H, 480 tokens against f32 with the chunks forced onto the GEMM: its IQ4_XS gate / up give moe_rg's logits bit
  //  for bit; its Q4_K down through the GEMM gave KL 0.01042 / 0.00884 against 0.00350 / 0.00176 (prose / code), the
  //  same top token 97.4 / 96.3 %. The down projection stays on moe_rg for every type: no local file has a down of
  //  another type to check it on (the Researcher's review, 2026-12-08))
  static const int q2gm_env = getenv("ARC_MOE_Q2_GEMM") ? (atoi(getenv("ARC_MOE_Q2_GEMM")) != 0 ? 1 : 0) : -1;
  const bool q2gemm = q2g && gemm_ok && !rgx && tm == 16 && T >= gemm_min && hp.moe_std && !hp.inkling && !hp.gemma &&
                      !w8_requant(L.ex_type[0]) && !w8_requant(L.ex_type[1]) &&
                      (q2gm_env >= 0 ? q2gm_env == 1 : gd.moe_q2_gemm);
  x.q2gemm = q2gemm;
  // (ARC_MOE_Q2_DOWN=1 / 0, else the kind's gemm::GpuDefaults::moe_q2_down, 2026-12-09: such a chunk's down projection
  //  through decode + GEMM too where it is Q4_K / Q5_K, decoded with its mins (decode_w8 -DW8_MINS, gemm.cl 103) and
  //  the per-16 activation sums moe_quant writes (-DMSUM, msum_): moe_rg's arithmetic, its terms summed per superblock
  //  instead of per 32-block. DP4a tiles only)
  static const int q2dn_env = getenv("ARC_MOE_Q2_DOWN") ? (atoi(getenv("ARC_MOE_Q2_DOWN")) != 0 ? 1 : 0) : -1;
  const bool q2dn = q2gemm && msum_ && (L.ex_type[2] == GGML_Q4_K || L.ex_type[2] == GGML_Q5_K) &&
                    (q2dn_env >= 0 ? q2dn_env == 1 : gd.moe_q2_down);
  x.q2dn = q2dn;
  // (ARC_INK_MOE_GEMM=1: this layer's gate / up through decode + GEMM where its types take it; see ink_moe_gemm_on)
  // (integrated GPUs since 2026-12-02: from 1,024 rows by default (more than 1,023), the per-tile kernels below, where
  //  they are faster: the laptop's 125H at chunk 4096, per tile / GEMM: pp512 151 / 112-123, pp1024 141-143 /
  //  160-167, pp2048 133-142 / 190-195; discrete cards more than 256 as before)
  static const int ink_gemm_min_env = getenv("ARC_INK_MOE_GEMM_MIN") ? atoi(getenv("ARC_INK_MOE_GEMM_MIN")) : -1;
  const int ink_gemm_min = ink_gemm_min_env >= 0 ? ink_gemm_min_env : zrt::integrated() ? 1023 : 256;
  const bool ink_g = ink_moe_gemm_on() && hp.inkling && moe_group_ > 0 && ink_gemm_part_ok(L, 0) &&
                     ink_gemm_part_ok(L, 1) && !tp_moe() && !q2g && tm == 16 && T > ink_gemm_min;
  // (NVFP4 experts in the per-tile kernels: exact per 16 since 2026-11-24 (decode.cl NV16, #45); ARC_NVFP4_FOLD=1 folds
  //  the two halves per 32 there too, as the prompt's decode_w8 / moe_rg do, for A/B; the fold not measured on the
  //  laptop)
  static const bool nv_fold = getenv("ARC_NVFP4_FOLD") && atoi(getenv("ARC_NVFP4_FOLD")) != 0;
  x.nv_fold = nv_fold;
  // (each layer's choice said once, the Researcher's run of a31263f: only 8 GEMM launches a forward against 96 per
  //  tile, as the per-32 types (NVFP4, IQ4_NL, Q5_0) were left out; they take the tiles' Q8_0 form now)
  // (the per-layer lines with ARC_INK_MOE_GEMM=1 asked for only; a default on prints its one line below)
  if (ink_moe_gemm_env() == 1 && hp.inkling && tm == 16 && T > ink_gemm_min && L.il >= 0 && L.il < 64 &&
      !(ink_gemm_layer_said_ >> L.il & 1ull)) {
    ink_gemm_layer_said_ |= 1ull << L.il;
    // (the form: Q8_16 for NVFP4 (exact per 16, from the expert cache), Q8_0 for the other per-32 types, else W8)
    auto form = [&](int i) {
      return L.ex_type[i] == GGML_NVFP4 && xc_ && !nv_fold ? "Q8_16" : is_per32_type(L.ex_type[i]) ? "Q8_0" : "W8";
    };
    const bool dn_ok = ink_gemm_part_ok(L, 2) && Fp % 256 == 0;
    zlog::eprintf("inferzero: ARC_INK_MOE_GEMM: layer %d, experts gate %s / up %s / down %s: gate / up %s%s, down %s%s\n",
                  L.il, ggml_type_name(L.ex_type[0]), ggml_type_name(L.ex_type[1]), ggml_type_name(L.ex_type[2]),
                  ink_g ? "decode + GEMM " : !(ink_gemm_part_ok(L, 0) && ink_gemm_part_ok(L, 1))
                                                 ? "per tile (a type decode_w8 / the GEMM do not take)"
                                                 : "per tile",
                  ink_g ? form(0) : "", ink_g && dn_ok ? "decode + GEMM " : "as before", ink_g && dn_ok ? form(2) : "");
  }
  if (ink_g && !ink_gemm_said_ && (ink_gemm_said_ = true))
    zlog::eprintf("inferzero: Inkling 2: the prompt's experts (gate / up and down) through decode + the int8 GEMM in the layers "
                  "whose types take it, chunks of more than %d rows (%s; W8 area of %d experts)\n",
                  ink_gemm_min,
                  ink_moe_gemm_env() == 1 ? "ARC_INK_MOE_GEMM=1" : (std::string(ink_kind()) + "; ARC_INK_MOE_GEMM=0 off").c_str(),
                  moe_group_);
  const bool use_rg = !ink_g && rg_ok && (rgx || (q2g && !q2gemm) || (gemm_ok && T < rg_max) || (g4 && !gemm_ok && g4_rg_gu) ||
                                          (tp_moe() && tp_rg_gu));
  // (ARC_INK_DOWN_TILE, 2026-11-29: Inkling 2's down projection of prompt chunks per tile (moe_down_q) instead of
  //  moe_rg. NVFP4 experts are then read exactly per 16 in the down projection too (moe_rg folds per 32): another
  //  rounding. The laptop's 125H, UD-IQ4_XS (NVFP4 experts in layers 0-19), 2026-12-01: pp512 67.5 -> 96.4 (+43 %),
  //  pp4096 44.5 -> 54.5 / 57.2 (+23 %); against f32 over 480 prompt tokens KL mean 0.0035 -> 0.0037, the same top
  //  token without near-ties 97.6 -> 98.1 %, max 0.040 (pos 24) -> 0.149 (pos 126, the per-tile kernels' own)).
  //  On by default for Inkling on an integrated GPU (the Researcher's decision, 2026-12-01); =0 off; =1 also where
  //  XMX is off or the down experts are NVFP4 on a discrete card (not measured there yet). ARC_MOE_RG_MIN set: that
  //  decides, as before)
  // (also NVFP4 expert layers on every GPU: hibagus's B70 (#92), Inkling 2K prompt, UD-Q4_K_XL (NVFP4 in 20 of 24
  //  layers) moe_down 2,275 ms against 238 with ggml-org's IQ4_NL. Chunks of more than 8 rows only, so generation's
  //  kernels are as before. The down kernel is the prompt tiles' single pass (no -DGU_TWO since 2026-11-24: the
  //  user's rule, GU2 for generation only; the laptop's moe_down with it forced here 1,565 ms, 1,021 without)
  static const int ink_down_env = getenv("ARC_INK_DOWN_TILE") ? (atoi(getenv("ARC_INK_DOWN_TILE")) != 0 ? 1 : 0) : -1;
  static const bool rg_min_set = getenv("ARC_MOE_RG_MIN") != nullptr;
  const bool down_tile = !rg_min_set && hp.inkling && !q2g && T > 8 &&
                         ((ink_down_env < 0 && zrt::integrated()) ||
                          ((ink_down_env == 1 || (ink_down_env < 0 && ink_alch())) &&
                           (zrt::integrated() || !xmx_ || L.ex_type[2] == GGML_NVFP4)));
  if (down_tile && !ink_down_tile_said_ && (ink_down_tile_said_ = true))
    zlog::eprintf("inferzero: Inkling 2: the prompt's expert down projection per tile, not moe_rg (%s)\n",
                  ink_down_env == 1 ? "ARC_INK_DOWN_TILE=1: an integrated GPU, XMX off or NVFP4 experts"
                  : ink_alch()      ? "Alchemist, as =1: XMX off or NVFP4 experts; ARC_INK_DOWN_TILE=0 off"
                                    : "an integrated GPU; ARC_INK_DOWN_TILE=0 off");
  // (ARC_INK_MOE_GEMM: the down projection too, K = Fp = 1,280: the expert records' down rows are padded to whole
  //  superblocks with zero bytes, which decode to zero codes and zero scales, and moe_quant (-DFV) writes h's tail as
  //  zeros with scale 0, so the padded blocks add exact zeros. Ahead of moe_rg and the per-tile down)
  const bool ink_dn = ink_g && ink_gemm_part_ok(L, 2) && Fp % 256 == 0;
  const bool rg_down = !ink_dn && !down_tile && rg_ok && !q2dn && (rgx || q2g || T < rg_max || !gemm_ok);
  const bool use_gemm = !use_rg && gemm_ok && tm == 16 && T >= gemm_min;
  // (ARC_MOE_GEMM_PAD: gate / up alone through decode + GEMM, padded experts; their down stays on moe_rg, rg_down)
  const bool use_gemm_gu = use_gemm || ink_g ||
                           (!use_rg && moe_group_ > 0 && Fp != F && moe_gemm_gu_layer_ok(L) && !tp_moe() &&
                            !hp.ds41 && tm == 16 && T >= gemm_min);
  x.use_rg = use_rg, x.use_gemm = use_gemm, x.use_gemm_gu = use_gemm_gu, x.rg_down = rg_down;
  x.ink_g = ink_g, x.ink_dn = ink_dn, x.down_tile = down_tile;
  // (the routes: gate / up, then the down projection)
  x.gu = use_rg ? gemm::Route::ExpertRg : use_gemm_gu ? gemm::Route::ExpertGemm
         : hp.moe_std ? gemm::Route::ExpertSmall : gemm::Route::ExpertTile;
  x.dn = rg_down ? gemm::Route::ExpertRg : use_gemm || ink_dn ? gemm::Route::ExpertGemm
         : hp.moe_std ? gemm::Route::ExpertSmall : gemm::Route::ExpertTile;
  // (ARC_MOE_GU2, 2026-11-29: the per-tile kernels' tiles in passes over K, the gate's sums then the up's, GU_MC slots
  //  a pass (ARC_MOE_GU_MC, default 4); ocloc 26.40 builds it spill-free in 128 registers on mtl / arl-h / dg2 / bmg,
  //  where one pass spilled up to 166 scratch messages on Xe-LPG. Q2F ignores it)
  // (by default on an integrated GPU for T <= 8 (the user, 2026-11-24, "generation only"); =0 off, =1 every chunk.
  //  Measured on the laptop's 125H, 2026-12-01: bit-identical (golden base / short on the 4B, 35B-A3B and Inkling,
  //  off / default / =1), no speed change (Inkling tg128 9.00 / 9.05 off and on, the 35B 22.0 / 21.9, pp512 alike),
  //  the spilling kernel forms 9 -> 5 (35B) and 14 -> 5 (Inkling), the TM 1 generation form among them. Kept on by
  //  default for the spill gate; the other iGPUs' speed with it is not measured yet)
  static const int gu2_env = getenv("ARC_MOE_GU2") ? (atoi(getenv("ARC_MOE_GU2")) != 0 ? 1 : 0) : -1;
  // (Alchemist running Inkling: as on iGPUs, up to 8 rows, since 2026-12-02; every chunk before, but in prompt chunks
  //  the per-tile form with it was 6 % slower on a B70; engine_xe2.h ink_alch)
  x.gu2 = gu2_env == 1 || (gu2_env < 0 && (zrt::integrated() || ink_alch()) && T <= 8);
  static const int gu_mc_env = getenv("ARC_MOE_GU_MC") ? gu_mc_pow2(atoi(getenv("ARC_MOE_GU_MC"))) : 0;
  x.gu_mc = gu_mc_env;
  if (x.gu2 && !gu2_said_ && (gu2_said_ = true))
    zlog::eprintf("inferzero: MoE experts per tile in passes over K, gate then up (%s:%s)\n",
                  gu2_env == 1  ? "ARC_MOE_GU2=1, every chunk"
                  : ink_alch()  ? "up to 8 rows, Alchemist, Inkling; ARC_MOE_GU2=0 off"
                                : "up to 8 rows on an integrated GPU; ARC_MOE_GU2=0 off",
                  expert_gu2_defs(x).c_str());
  // (prompt tiles: the activation scales transposed first, a token's 80 scales then one coalesced read instead of
  //  16 lanes in 16 rows; Flash Next 4K prompt: gate / up 8.6 -> 7.0 s with the scales left out entirely)
  static const bool asct_on = !getenv("ARC_MOE_ASCT") || atoi(getenv("ARC_MOE_ASCT")) != 0;
  x.asct = asct_on && tm > 1 && !q2f;
  // (the per-tile kernels' register file, ARC_MOE_GRF=256 (an A/B; read once: every MoE layer of every token). Gate /
  //  up: the fused two passes at 256 always (tiles of more than one slot). Down: two passes fused at 256, as gate / up;
  //  with 128 the sums spilled, ocloc: 28-61 scratch messages. ARC_MOE_GRF=256, 2026-11-29: the down projection's
  //  prompt tiles (TM 8 / 16) at 256 too, as gate / up already take it; ocloc 26.40: the single-pass form spills
  //  nothing at 256 on mtl / arl-h / dg2 / bmg-g21 / bmg-g31; generation's forms stay 128. Before, ARC_MOE_GRF=256
  //  changed gate / up alone: CHANGELOG 2026-12-01)
  static const bool moe_grf256 = !grf_env("ARC_MOE_GRF").empty();
  // (2026-12-07: gate / up's 16-slot prompt tile at 256 too, Q2F or not. Fast mode's form (-DQT=23 -DTM=16 -DASCT,
  //  no Q2F) spilled 1,152 bytes a thread at 128 on the laptop (driver 32.0.101.9175: 62 scratch messages; Q4_K 111);
  //  at 256 none. TM 8 and the down projection's tiles spill nothing at 128 and stay there.
  //  2026-12-08: the fused two passes' one-token tile (Q2F, TM 1: precise generation) at 256 too, as down already
  //  is. At 128 it spilled, ocloc 26.40: Xe-LPG Q4_K / Q5_K / Q6_K 32-70 scratch messages, Alchemist Q4_K / Q5_K
  //  6-41 (the laptop's driver: Q5_K 896 bytes a thread); at 256 none on mtl-h / arl-h / lnl-m / dg2-g10 / bmg-g21 /
  //  ptl-h, Q4_0 / Q8_0 / the K-quants / IQ4_NL / IQ4_XS, with and without XCACHE)
  //  2026-12-08 too: on the 140T and Alchemist (gemm::GpuDefaults::moe_small256) the smaller forms that spill at
  //  128, ocloc 26.40 (scratch messages at 128, dg2-g10 / arl-h / mtl-h; 0 at 256 on all three, every type checked): gate / up TM 8 the K-quants 22-68, the others 0 / 0 / 21-46; TM 4
  //  the K-quants 0-37; TM 1 Q3_K / Q5_K 16-42. Down TM 8 every type 67-219; TM 4 every type on mtl-h 14-88, the
  //  K-quants on dg2-g10 / arl-h 16-42; TM 1-2 Q3_K / Q5_K 10-36, Q4_K TM 2 on mtl-h 12. An A770's logs (#125,
  //  driver 26.40) showed these spills: TM 8 1,056-1,216 bytes a thread, down TM 8 1,024-1,696.
  //  Bit for bit: the register file only. ARC_MOE_SMALL_GRF=256 / 128: these forms at 256 / as before on any kind,
  //  else the kind's default)
  const auto kq_t = [](uint32_t t) { return t >= GGML_Q2_K && t <= GGML_Q6_K; };
  const auto k35_t = [](uint32_t t) { return t == GGML_Q3_K || t == GGML_Q5_K; };
  static const int small_e = getenv("ARC_MOE_SMALL_GRF") ? atoi(getenv("ARC_MOE_SMALL_GRF")) : 0;
  const bool s256 = small_e == 256 ? true : small_e == 128 ? false : gd.moe_small256 || (gd.moe_small256_chunks && !x.gu2);
  const bool gu_kq = kq_t(L.ex_type[0]) || kq_t(L.ex_type[1]), gu_k35 = k35_t(L.ex_type[0]) || k35_t(L.ex_type[1]);
  const bool dn_kq = kq_t(L.ex_type[2]), dn_k35 = k35_t(L.ex_type[2]);
  // (2026-12-09: precise mode's one-token tile (Q2F, TM 1) at 128 registers where its type spills nothing there on
  //  this kind (q2f_t1_fits128), the default on Xe-LPG and the 140T (gemm::GpuDefaults::q2f_fit). The laptop's 125H,
  //  Qwen4 35B UD-IQ4_XS: IQ4_XS gate / up 448 / 443 -> 407 / 406 ms over 64 tokens; every 256 form that spent the
  //  registers on reads in flight, tables or shuffles was slower (docs/kernel-limits.md). Bit for bit: the register
  //  file only. ARC_MOE_Q2F_GRF=256: 256 as before on any kind; =fit: the 128 form on any kind where the type fits)
  static const std::string q2f_e = getenv("ARC_MOE_Q2F_GRF") ? getenv("ARC_MOE_Q2F_GRF") : "";
  const bool q2f_fit = q2f_e == "256" ? false : q2f_e == "fit" ? true : gd.q2f_fit;
  const bool gu_q2f256 = q2f && !(q2f_fit && tm == 1 && q2f_t1_fits128(L.ex_type[0], false) &&
                                  q2f_t1_fits128(L.ex_type[1], false));
  // (a Q4_K down stays at 4 rows and 256 registers: at 2 rows it fits 128 without spills (ocloc 26.40, mtl-h / arl-h)
  //  and is bit for bit, but the laptop's 125H measured moe_down 341 / 332 -> 382 / 381 ms over 64 tokens, A B B A,
  //  Qwen4 35B precise, 2026-12-09: slower, not taken)
  const bool dn_q2f256 = q2f && !(q2f_fit && tm == 1 && q2f_t1_fits128(L.ex_type[2], true));
  // (Lunar Lake, 2026-12-09: the prompt tiles too, TM 4 / 8 (precise, -DQ2F, with and without -DGU_TWO) and TM 8 / 16
  //  (fast, with and without -DASCT), at 128 where the type fits (gemm::GpuDefaults::moe_tiles128): ocloc 26.40 lnl-m,
  //  IQ3_S / IQ2_S / IQ4_XS / IQ4_NL / Q4_K / Q5_K / Q6_K / Q8_0, with and without -DXCACHE, 352 forms: 0 scratch
  //  messages at 128 and the same instructions as at 256 (within 6), but IQ4_NL's down at TM 4, 4 rows (the compiler's
  //  own note: "spilled around 9-21"), which stays at 256. a1ex4's 140V (#128), Qwen4 UD-IQ4_XS precise before RG_KQ:
  //  moe_gateup 11,959 -> 9,035 ms and moe_down 7,711 -> 5,848 ms at 128, ARC_GRF=all=256 gate / up 20.5 s. Bit for
  //  bit. ARC_MOE_GRF=256 / ARC_MOE_Q2F_GRF=256 put them back at 256)
  const auto tile_fit = [&](uint32_t t, bool down) {
    if (!gd.moe_tiles128 || tm == 1 || moe_grf256) return false;
    if (q2f && q2f_e == "256") return false;
    if (down && t == GGML_IQ4_NL && tm <= 4 && x.dn_rows > 1) return false;
    return t == GGML_IQ3_S || t == GGML_IQ2_S || t == GGML_IQ4_XS || t == GGML_IQ4_NL || t == GGML_Q4_K ||
           t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_Q8_0;
  };
  const bool gu_t128 = tile_fit(L.ex_type[0], false) && tile_fit(L.ex_type[1], false);
  const bool dn_t128 = tile_fit(L.ex_type[2], true);
  x.gu_grf256 = !gu_t128 && (gu_q2f256 || tm >= 16 || moe_grf256 || (s256 && (tm >= 8 || (gu_kq && tm >= 4) || gu_k35)));
  // (Xe-LPG, the down tile of Q3_K / Q5_K without the expert cache (experts resident): it spills at 128 there too,
  //  ocloc 26.40 mtl-h TM 1, 2 rows 7, 4 rows 14-32 scratch messages; with -DXCACHE none, nor any other type's. At
  //  256 none. The 140T's moe_down_q -DQT=14 -DGROWS=4 -DTM=1 -DXCACHE -DGU_TWO, 96 bytes a thread with its driver's
  //  26.05 (#127), builds without a spill with 26.40 on mtl-h / arl-h / dg2-g10, at 2 and 4 rows: left at 128)
  const bool dn_lpg = !small_e && gemm_kind() == gemm::Kind::XeLPG && dn_k35 && !xc_;
  x.dn_grf256 = !dn_t128 && (dn_q2f256 || (tm >= 8 && moe_grf256) || (s256 && (tm >= 4 || (dn_kq && tm >= 2) || dn_k35)) ||
                             dn_lpg);
  // (ARC_MOE_DN_QIN=1, 2026-12-10, plan-b60-generation step 2: one token's down kernel reads the slot's f32 h and each
  //  lane quantizes the 32-value block it reads, moe_quant's steps, so the moe_quant launch goes: a launch less a MoE
  //  layer, bit for bit. On moe_down_q's one-token forms (decode_moe.cl: the vector decoders' MOE_T1 path, and since
  //  2026-12-11 the staged window's, so Q4_K / Q5_K and the other types too), not with the down through decode + GEMM's
  //  mins (q2dn, which needs moe_quant's sums) or padded expert rows (-DFV's packed tail). Two passes (q2f, precise
  //  mode) too since 2026-12-11, step 2a: the residual's block quantized in the kernel as well. The plan's qin
  //  (zero/gemm/moe_plan.h, ARC_MOE_PLAN, the kind's default; ARC_MOE_DN_QIN its alias). Opt-in: see
  //  docs/before-after.md for its numbers)
  {
    const gemm::MoePlan& mp = moe_plan();
    x.dn_qin = mp.qin && tm == 1 && x.dn == gemm::Route::ExpertSmall && !x.q2dn && hp.n_ff_exp_pad == hp.n_ff_exp;
    // (asked for but not on this layer's one-token form: said once a reason, so an owner's log shows it)
    if (mp.qin && tm == 1 && !x.dn_qin)
      moe_plan_skip("qin 1 (not on " + std::string(x.dn != gemm::Route::ExpertSmall ? "this down route"
                                                    : x.q2dn                       ? "the down with mins"
                                                                                   : "padded expert rows") + ")");
    // (its register file and rows, from ocloc 26.40 on mtl-h / arl-h / dg2-g10 / bmg-g21 / bmg-g31, every down type, TM 1,
    //  with and without -DXCACHE, 2026-12-11; the register file and the rows change no result, each row's sum its own:
    //  - the precise mode (two planes) at 256: at 128 106-156 scratch messages on every type; at 256 none at 4 rows
    //    but the codebook forms IQ1_S (arl-h 6), IQ3_XXS (dg2-g10 2) and IQ3_S (dg2-g10 4), which take 2 rows (none);
    //  - the fast mode at the plan's own register file, but Q3_K / Q5_K / Q6_K / IQ2_XS / IQ3_S / IQ2_S at more than 2
    //    rows, 2-9 scratch messages at 128: at 256 (none). Every 2-row form 0 at 128. Q6_K's vector form spilled
    //    64 bytes a thread at 128 on the laptop too (--spill-scan))
    if (x.dn_qin) {
      const uint32_t dt = L.ex_type[2];
      const auto is = [dt](std::initializer_list<uint32_t> l) { for (uint32_t u : l) if (u == dt) return true; return false; };
      if (q2f) {
        x.dn_grf256 = true;
        if (x.dn_rows > 2 && is({GGML_IQ1_S, GGML_IQ3_XXS, GGML_IQ3_S})) x.dn_rows = 2;
      } else if (x.dn_rows > 2 && is({GGML_Q3_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ2_XS, GGML_IQ3_S, GGML_IQ2_S})) {
        x.dn_grf256 = true;
      }
    }
  }
  // (moe_rg: ARC_MOE_RG_NY, its tile work-groups (a test), ARC_RG_IMUL)
  static const int rg_ny_env = getenv("ARC_MOE_RG_NY") ? atoi(getenv("ARC_MOE_RG_NY")) : 0;
  static const bool rg_imul = getenv("ARC_RG_IMUL") && atoi(getenv("ARC_RG_IMUL")) != 0;
  x.rg_ny = rg_ny_env, x.rg_imul = rg_imul;
  // (ARC_MOE_RG_TM, item 7 step 1: where moe_rg runs here and a part of the layer takes its XMX form, that form's
  //  tiles of 32 / 64 slots, a second tile list from moe_scan (-DTM2); everything else keeps the 16-slot tiles)
  const int rg_tm = moe_rg_tm_want();
  x.rg_tm = rg_tm != 16 && tm == 16 && (use_rg || rg_down) && mtiles2_ &&
                    (rgx_part(L, 0) || rgx_part(L, 1) || rgx_part(L, 2))
                ? rg_tm
                : 16;
  x.rg_max_tiles = most_tiles(x.rg_tm);
  // (moe_gemm: ARC_MOE_CG / ARC_MOE_WY: sub-groups per work-group along the columns / the tiles, default 1 x 1 (the
  //  kind's entry: a Data Center GPU Max CG 4); the same sums in the same order whatever the shape. At most 32
  //  sub-groups per work-group: CG 1 / 2 / 4, WY up to 32 / CG; self audit 2026-11-08)
  static const int mcg_e = getenv("ARC_MOE_CG") ? std::clamp(atoi(getenv("ARC_MOE_CG")), 1, 4) : 0;
  static const int mwy_e = getenv("ARC_MOE_WY") ? std::max(1, atoi(getenv("ARC_MOE_WY"))) : 1;  // (read once)
  x.cg = mcg_e ? mcg_e : gd.moe_cg;
  x.wy = std::min(mwy_e, 32 / (x.cg == 3 ? 2 : x.cg));
  // (the line once: a member flag checked first, so the per-token path takes no lock and builds no string; the
  //  Researcher's review of f1d38f9)
  // (what takes which path, said as it is (the Researcher's question after skipzx-lab's run; the paths of 2026-12-01):
  //  exact per 16 wherever the per-tile kernels run (generation, short chunks, Inkling's down projection per tile on
  //  an integrated GPU, ARC_INK_DOWN_TILE) and through ARC_INK_MOE_GEMM's GEMM (its Q8_16 form); folded per 32 where a
  //  chunk takes moe_rg or the standard decode + GEMM (decode_w8 PER32))
  if (!nv16_said_ && (L.ex_type[0] == GGML_NVFP4 || L.ex_type[2] == GGML_NVFP4) && (nv16_said_ = true) &&
      first_for_device("nvfp4_per16")) {
    if (nv_fold)
      zlog::eprintf("inferzero: NVFP4 experts: the two scales folded per 32 everywhere (ARC_NVFP4_FOLD=1)\n");
    else
      zlog::eprintf("inferzero: NVFP4 experts: exact per 16 in the per-tile kernels (generation, chunks under %d tokens, "
                    "Inkling's prompt down projection per tile) and through ARC_INK_MOE_GEMM's GEMM; folded per 32 where "
                    "a chunk takes moe_rg or the standard decode + GEMM (ARC_NVFP4_FOLD=1: folded everywhere)\n", rg_min);
  }
  return p;
}

// ---- the per-tile kernels' options, from the plan
// (-DGU_TWO / -DGU_MC: gate then up in passes over K; in both kernels' options, as before)
static std::string expert_gu2_defs(const gemm::ExpertParams& x) {
  std::string d;
  if (x.gu2) {
    d = " -DGU_TWO";
    if (x.gu_mc > 0) d += " -DGU_MC=" + std::to_string(x.gu_mc);
  }
  return d;
}
std::string expert_xdefs(const gemm::ExpertParams& x) const {
  return (xc_ ? std::string(" -DXCACHE") : std::string()) + expert_gu2_defs(x);
}
// (the two passes fused: -DQ2F with the residual's offsets)
std::string expert_q2f_defs(const gemm::ExpertParams& x) const {
  return x.q2f ? " -DQ2F" + q2_defs_ + " -DQ2M=" + std::to_string(q2m_hq_) + " -DQ2MS=" + std::to_string(q2m_sc_ / 4)
               : std::string();
}
static std::string expert_nv_defs(const gemm::ExpertParams& x, uint32_t t) {
  return t == GGML_NVFP4 && x.nv_fold ? std::string(" -DNV_FOLD") : std::string();
}
static constexpr const char* kGrf256 = "-cl-intel-256-GRF-per-thread ";

// ---- --prof's bytes and operations of a prompt chunk's expert launches (logging only)
// (the chunk's experts e0..e1 that have slots, their slots, and the slots padded to tiles of tm: from prof_cnt_, read
//  back after moe_scan when profiling, engine_moe.h. known false: not profiling, or not known (a split model))
struct ProfX {
  bool known = false;
  uint64_t experts = 0, slots = 0, padded = 0;
};
ProfX prof_x(int tm, int e0 = 0, int e1 = -1) const {
  ProfX p;
  if (prof_cnt_.empty()) return p;
  p.known = true;
  if (e1 < 0 || e1 > (int)prof_cnt_.size()) e1 = (int)prof_cnt_.size();
  for (int e = e0; e < e1; ++e) {
    const int c = prof_cnt_[e];
    if (c <= 0) continue;
    p.experts++, p.slots += c, p.padded += (uint64_t)(c + tm - 1) / tm * tm;
  }
  return p;
}
// (one expert launch's bytes, the least it moves: each used expert's N rows of wrow bytes (its weights, K values a
//  row), each slot's int8 row of K values with an f32 scale per 32 (passes: a two-pass launch reads two), and each
//  slot's N f32 outputs, read too where it accumulates (acc). Operations: 2 x the padded slots x N x K a pass)
static uint64_t prof_x_bytes(const ProfX& p, uint64_t N, uint64_t K, uint64_t wrow, int acc, int passes = 1) {
  return p.experts * N * wrow + p.slots * passes * (K + K / 32 * 4) + p.slots * N * 4 * (acc ? 2 : 1);
}
static uint64_t prof_x_ops(const ProfX& p, uint64_t N, uint64_t K, int passes = 1) { return 2ull * p.padded * N * K * passes; }

// ExpertSmall, gate / up: standard expert types per tile (zero/kernels/decode.cl moe_gateup_q) over the tiles in
// `tiles`, the expert table xtab (the layer's row in host memory, or its copy on the GPU for a split token's misses)
void mm_expert_small_gu(const Layer& L, const gemm::ExpertParams& x, int T, int Mp, cl_mem tiles, cl_mem xtab) {
  const int E = hp.n_embd, F = hp.n_ff_exp, Fp = hp.n_ff_exp_pad, NU = hp.n_expert_used, tm = x.tm;
  const bool ink = hp.inkling;
  const int grows = x.gu_rows;
  // (tried 2026-11-05: the tile's activations loaded once per step into local memory for the work-group's 16
  //  rows, two work-group barriers a step: bit-identical but gate / up 6.2 -> 9.6 s of a Flash Next 4K prompt)
  const std::string hld = (Fp != F ? " -DHLD=" + std::to_string(Fp) : std::string()) + (hp.gemma ? " -DMOE_GELU" : "") +
                          (ink ? ink_situ_defs() : std::string());
  const bool t1_kq = tm == 1 && moe_t1_kq_on() && (L.ex_type[0] == GGML_Q4_K || L.ex_type[0] == GGML_Q5_K);
  const std::string gopts = std::string(x.gu_grf256 ? kGrf256 : "") + "-DMOE_Q -DQT=" + std::to_string(L.ex_type[0]) +
                            " -DGROWS=" + std::to_string(grows) + " -DTM=" + std::to_string(tm) +
                            (x.gu_rl > 1 ? " -DGU_RL=" + std::to_string(x.gu_rl) : std::string()) + expert_xdefs(x) + hld +
                            expert_q2f_defs(x) + (x.asct ? " -DASCT" : "") + ds_swi_defs() + expert_nv_defs(x, L.ex_type[0]) +
                            (t1_kq ? " -DMOE_VB_KQ" : "");
  // (the first tile build's options with ARC_GEMM_PLAN=1 only: -DGU_TWO in them)
  static const bool plan_on = getenv("ARC_GEMM_PLAN") && atoi(getenv("ARC_GEMM_PLAN")) != 0;
  static bool gopts_said = false;
  if (plan_on && x.gu2 && tm > 1 && !gopts_said && (gopts_said = true))
    zlog::eprintf("inferzero: ARC_MOE_GU2: moe_gateup_q built with %s\n", gopts.c_str());
  cl_kernel k = kernel("decode", gopts, "moe_gateup_q");
  int M = Mp, K = E, FF = F;
  cl_mem sc = asc_;
  if (x.asct) {
    cl_kernel t = kernel("ops", "", "asc_transpose");
    int MM = Mp, KB = E / 32;
    set_args(t, 0, asc_, MM, KB, asct_);
    size_t g2[2] = {((size_t)KB + 15) / 16 * 16, (size_t)Mp};
    launch_bytes(2ull * Mp * KB * 4);  // (--prof: the scales read and written)
    run("moe_gateup", t, 2, g2, nullptr);
    sc = asct_;
  }
  if (xc_) {
    set_args(k, 0, xtab, xtab, FF, K, tabs_, aq_, sc, M, tiles, stok_, mh_, xtab, xoff(L, 0), xoff(L, 1));
  } else {
    set_args(k, 0, L.ex_q[0], L.ex_q[1], FF, K, tabs_, aq_, sc, M, tiles, stok_, mh_);
  }
  if (ink) set_last_arg(k, ink_esc_gu(L.il));  // (-DMOE_SITU's gate-up scales: the last argument, 11 / 14)
  const size_t sgs = ((size_t)(F + grows - 1) / grows + x.gu_rl - 1) / x.gu_rl;  // (sub-groups: GU_RL row groups each)
  size_t gws[2] = {(sgs * 16 + 255) / 256 * 256, x.max_tiles}, lws[2] = {256, 1};
  // (--prof's bytes, one token over its whole tile list: its NU experts' gate and up rows, its int8 row and scales,
  //  the h rows written. A prompt's tiles and their experts are known on the GPU only: no figure there)
  // (2026-12-08: and its int8 operations, both passes where -DQ2F runs two; a prompt chunk's from prof_x, --prof only)
  const int gp = x.q2f ? 2 : 1;
  if (T == 1 && tiles == mtiles_) {
    launch_bytes((uint64_t)NU * (2ull * F * (E / 256) * gguf_sb_bytes(L.ex_type[0]) + (uint64_t)F * 4) + E + E / 32 * 4,
                 2ull * NU * 2 * F * E * gp);
  } else if (tiles == mtiles_) {
    const ProfX p = prof_x(tm);
    if (p.known)
      launch_bytes(p.experts * 2ull * F * (E / 256) * gguf_sb_bytes(L.ex_type[0]) + p.slots * gp * (E + E / 32 * 4) +
                       p.slots * (uint64_t)F * 4,
                   prof_x_ops(p, 2ull * F, E, gp));
  }
  run("moe_gateup", k, 2, gws, lws);
}
// ExpertSmall, down: decode.cl moe_down_q over the tiles in `tiles`, routing-weighted into my_
void mm_expert_small_dn(const Layer& L, const gemm::ExpertParams& x, int T, cl_mem tiles, cl_mem xtab) {
  const int E = hp.n_embd, F = hp.n_ff_exp, Fp = hp.n_ff_exp_pad, NU = hp.n_expert_used, tm = x.tm;
  const int grows = x.dn_rows;
  const bool t1_kq = tm == 1 && moe_t1_kq_on() && (L.ex_type[2] == GGML_Q4_K || L.ex_type[2] == GGML_Q5_K);
  cl_kernel k = kernel("decode", std::string(x.dn_grf256 ? kGrf256 : "") + "-DMOE_Q -DQT=" + std::to_string(L.ex_type[2]) +
                                     " -DGROWS=" + std::to_string(grows) + " -DTM=" + std::to_string(tm) +
                                     (x.dn_rl > 1 ? " -DDN_RL=" + std::to_string(x.dn_rl) : std::string()) + expert_xdefs(x) +
                                     (Fp != F ? " -DFV=" + std::to_string(F) : std::string()) + expert_q2f_defs(x) +
                                     expert_nv_defs(x, L.ex_type[2]) +
                                     (x.dn_qin ? " -DDN_QIN" : "") + (t1_kq ? " -DMOE_VB_KQ" : ""),
                       "moe_down_q");
  int NN = E, K = Fp, S = slots_;
  cl_mem hin = x.dn_qin ? mh_ : mhq_;  // (-DDN_QIN: the f32 h, quantized in the kernel; mhsc_ then unread)
  if (xc_)
    set_args(k, 0, xtab, NN, K, tabs_, hin, mhsc_, S, tiles, swt_, my_, xtab, xoff(L, 2));
  else
    set_args(k, 0, L.ex_q[2], NN, K, tabs_, hin, mhsc_, S, tiles, swt_, my_);
  const size_t sgs = ((size_t)(E + grows - 1) / grows + x.dn_rl - 1) / x.dn_rl;  // (sub-groups: DN_RL row groups each)
  size_t gws[2] = {(sgs * 16 + 255) / 256 * 256, x.max_tiles}, lws[2] = {256, 1};
  // (--prof's bytes, one token over its whole tile list: its NU experts' down rows, their int8 h rows and scales,
  //  each expert's output row written)
  const int dp = x.q2f ? 2 : 1;
  if (T == 1 && tiles == mtiles_) {
    launch_bytes((uint64_t)NU * ((uint64_t)E * (Fp / 256) * gguf_sb_bytes(L.ex_type[2]) + Fp + Fp / 32 * 4 + (uint64_t)E * 4),
                 2ull * NU * E * Fp * dp);
  } else if (tiles == mtiles_) {
    const ProfX p = prof_x(tm);
    if (p.known)
      launch_bytes(prof_x_bytes(p, E, Fp, (uint64_t)(Fp / 256) * gguf_sb_bytes(L.ex_type[2]), 0, dp), prof_x_ops(p, E, Fp, dp));
  }
  run("moe_down", k, 2, gws, lws);
}
// ExpertTile: the GSQ experts (not moe_std) per tile, moe.cl moe_gateup / moe_down, built with the routing's options
// (defs: the experts, their count used and the tile)
void mm_expert_tile_gu(const Layer& L, const gemm::ExpertParams& x, int Mp, const std::string& defs) {
  const int E = hp.n_embd;
  int F = hp.n_ff_exp;
  cl_kernel k = kernel("moe", defs, "moe_gateup");
  int M = Mp, K = E;
  set_args(k, 0, L.ex_q[0], L.ex_s[0], L.ex_q[1], L.ex_s[1], aq_, asc_, M, K, F, mtiles_, stok_, mh_);
  size_t gws[2] = {(size_t)F, x.max_tiles}, lws[2] = {16, 1};
  run("moe_gateup", k, 2, gws, lws);
}
void mm_expert_tile_dn(const Layer& L, const gemm::ExpertParams& x, const std::string& defs) {
  int E = hp.n_embd, F = hp.n_ff_exp;
  cl_kernel k = kernel("moe", defs, "moe_down");
  set_args(k, 0, L.ex_q[2], L.ex_s[2], mhq_, mhsc_, slots_, F, E, mtiles_, swt_, my_);
  size_t gws[2] = {(size_t)E, x.max_tiles}, lws[2] = {16, 1};
  run("moe_down", k, 2, gws, lws);
}

// ---- the routes' type rules and moe_rg / moe_gemm, moved from zero/engine_moe.h; moe_gemm_kernel from zero/engine_setup.h
static bool moe_gemm_part_ok(const Layer& L, int i) {
  // (the per-tile GEMM has no min term and no native Q8_0 form)
  return is_w8_type(L.ex_type[i]) && L.ex_type[i] != GGML_Q8_0 && L.ex_type[i] != GGML_Q4_0 && w8_variant(L.ex_type[i]) < 2;
}
static bool moe_gemm_layer_ok(const Layer& L) {
  return moe_gemm_part_ok(L, 0) && moe_gemm_part_ok(L, 1) && moe_gemm_part_ok(L, 2);
}
// ARC_MOE_GEMM_PAD=1 (2026-11-17, opt-in): decode + GEMM for the gate / up of experts whose width is padded (Flash
// Next: F 640 in rows of Fp 768), their down projection staying on moe_rg. A Pro B70's Flash Next 4K / 16K prompt
// spent 45 / 42 % of its GPU time in moe_gateup on the per-tile kernel (DP4a, decoding IQ3_S in the GEMM), where the
// 35B's experts take decode + the XMX GEMM (joshdev-de, issue #27). Gate / up are N = F rows (a multiple of 16) of K =
// n_embd values (a multiple of 256): the GEMM takes them as they are, writing h at the row stride Fp; moe_quant
// reads its first F columns (FV) only. Not bit-identical to the per-tile kernel (another summation order): KL-checked
// On by default since 2026-11-17 on discrete cards with 16-lane XMX: a Pro B70's Flash Next 4K prompt 1,182 -> 1,414
// tok/s (moe_gateup 1,504 -> 506 ms; joshdev-de, issue #27, release 2026.11.17.03); the laptop's KL against the
// per-tile kernel 0.00000. iGPUs and 8-lane GPUs keep the per-tile kernel (slower there without 16-lane XMX: the
// decode of every expert costs more than the GEMM saves). ARC_MOE_GEMM_PAD=0 / 1 force it
bool moe_gemm_pad_on() const {
  static const char* e = getenv("ARC_MOE_GEMM_PAD");  // (read once: every MoE layer)
  const bool on = e ? atoi(e) != 0 : (!zrt::integrated() && xmx_ && !cl_.sg8);
  // (not Gemma 4 26B (704 padded to 768): its experts take GELU, which moe_gemm's fused epilogue lacks, and its two
  //  passes go to moe_rg anyway; audit 2026-11-17)
  return on && hp.n_ff_exp_pad != hp.n_ff_exp && !hp.gemma;
}
bool moe_gemm_gu_layer_ok(const Layer& L) const {
  return hp.n_ff_exp_pad == hp.n_ff_exp ? moe_gemm_layer_ok(L)
                                        : moe_gemm_pad_on() && moe_gemm_part_ok(L, 0) && moe_gemm_part_ok(L, 1);
}
bool moe_gemm_ok() const {
  if (!hp.moe_std) return false;
  // (ARC_INK_MOE_GEMM=1: Inkling 2 decided per layer, so the buffers once any layer takes decode + GEMM; a layer whose
  //  expert types the GEMM does not take (BF16 / Q8_0 in some files) keeps its per-tile kernels instead of blocking the
  //  whole model)
  if (ink_moe_gemm_on() && hp.inkling) {  // (gate / up only: K = n_embd; the down's K = 1152 is no whole superblocks)
    for (const Layer& L : layers_)
      if (ink_gemm_part_ok(L, 0) && ink_gemm_part_ok(L, 1)) return true;
    return false;
  }
  for (const Layer& L : layers_)
    if (!moe_gemm_gu_layer_ok(L)) return false;
  return true;
}
// ARC_INK_MOE_GEMM=1 (opt-in, 2026-11-24): Inkling 2's prompt experts through decode + the int8 GEMM, per layer, for
// chunks of more than ARC_INK_MOE_GEMM_MIN rows (default 256). The laptop's 125H: the prompt >55 % moe_gateup +
// moe_down on the per-tile DP4a kernels; oneDNN's batched expert GEMM of the 35B 1.7x ours. Each chunk decodes the
// layer's experts to W8 once (moe_group_ at a time) and runs one GEMM over their tiles, instead of decoding a block for
// every 16 slots. Gate / up in the padded experts' form (ARC_MOE_GEMM_PAD's: N = F rows of K = n_embd, h at the row
// stride Fp) and the down projection at K = Fp (padded rows, below), each layer whose types it takes; the others as
// before. NVFP4 in the Q8_16 form (exact per 16, from the expert cache), the other per-32 types as Q8_0, the rest W8.
// Another order of sums than the per-tile kernels: KL-checked. Extra memory: the W8 area of moe_group_ experts (the
// start line). Checked on the laptop's 125H, 2026-12-01, Inkling 2 Mini UD-IQ4_XS (NVFP4 experts in layers 0-19, every
// layer 0-23 through the GEMM): against f32 over 480 prompt tokens KL mean 0.00370 -> 0.00347, max 0.149 -> 0.053
// (pos 126), the same top token without near-ties 98.1 -> 98.7 %; speed against the default (the down per tile):
// pp512 ~100 -> 87-96 (slower), pp4096 ~60 -> ~60. On DP4a the per-tile kernels are as fast; opt-in, for XMX cards to
// measure (the GEMM on XMX).
// (a part ARC_INK_MOE_GEMM takes: moe_gemm_part_ok's types, and the per-32 ones (NVFP4, IQ4_NL, Q5_0, Q8_0: W8
//  variant 4), which decode_w8 writes in the GEMM's native Q8_0 layout (decode.cl PER32) and the tiles then run as
//  QTYPE 8 (moe_gemm_qtype). ocloc 26.40, gemm.cl -DMOE_TILES -DQTYPE=8 at 256 registers, with and without situ: 0
//  scratch messages on mtl and bmg-g21; arl-h 4 and dg2-g10 50 without situ (other GPUs: Sunday). Inkling only, so
//  the other models' decode + GEMM choices are as before)
static bool ink_gemm_part_ok(const Layer& L, int i) {
  return moe_gemm_part_ok(L, i) || (is_w8_type(L.ex_type[i]) && w8_variant(L.ex_type[i]) == 4);
}
static int moe_gemm_qtype(uint32_t t) { return w8_variant(t) == 4 ? (int)GGML_Q8_0 : 100 + w8_variant(t); }
// (on by default on Alchemist since 2026-12-02, engine_xe2.h ink_alch; =0 off there)
static int ink_moe_gemm_env() {  // (-1 unset, 0 off, 1 on)
  static const int v = getenv("ARC_INK_MOE_GEMM") ? (atoi(getenv("ARC_INK_MOE_GEMM")) != 0 ? 1 : 0) : -1;
  return v;
}
// (and on B-series since 2026-12-02, engine_xe2.h ink_bseries; and on integrated GPUs for chunks of more than
//  ARC_INK_MOE_GEMM_MIN rows, 1,024 there, with the big chunks of ink_chunk_igpu, the same day)
bool ink_moe_gemm_on() const {
  return ink_moe_gemm_env() == 1 || (ink_moe_gemm_env() < 0 && (ink_disc4() || (hp.inkling && zrt::integrated())));
}
// moe_rg's types: no per-block mins, not requantized by decode_w8 (IQ1_M: its own scale layout)
// (ARC_MOE_RG_KQ=1, opt-in since 2026-12-07: Q4_K / Q5_K too, with their mins, decode_moe.cl RG_MIN. Unsloth's UD
//  files mix them in (Qwen4 35B-A3B UD-IQ4_XS: the down projection Q4_K), so their layers took no moe_rg: Qwen4's
//  precise mode ran its prompt through the per-tile kernels, ~450 tok/s on a B60 against 818-1,085 for the files whose
//  experts moe_rg takes)
// (the default since 2026-12-08 on the kinds whose entry says so, gemm::KindEntry::moe_rg_kq: Xe-LPG and Alchemist;
//  ARC_MOE_RG_KQ=0 off there, =1 on everywhere)
bool moe_rg_kq_on() const {
  static const int env = getenv("ARC_MOE_RG_KQ") ? (atoi(getenv("ARC_MOE_RG_KQ")) != 0 ? 1 : 0) : -1;
  return env >= 0 ? env == 1 : gemm_defaults().moe_rg_kq;
}
bool moe_rg_type(uint32_t t) const {
  return is_per32_type(t) || t == GGML_IQ4_XS || t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_XXS ||
         t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_Q6_K || t == GGML_Q3_K ||
         ((t == GGML_Q4_K || t == GGML_Q5_K) && moe_rg_kq_on());
}
// moe_rg's tile slots a half-pass (decode_moe.cl RG_TH): ARC_MOE_RG_TH (8 or 16) or the kind's (gemm::KindEntry::moe_rg_th)
int moe_rg_th() const {
  static const int env = getenv("ARC_MOE_RG_TH") ? atoi(getenv("ARC_MOE_RG_TH")) : 0;
  if (env == 8 || env == 16) return env;
  return gemm_defaults().moe_rg_th;
}
// moe_rg's XMX form in tiles of 32 / 64 slots (decode_moe.cl RG_TM): ARC_MOE_RG_TM (16, 32 or 64) or the kind's
// (gemm::KindEntry::moe_rg_tm). Only that form on 16 lanes with whole tiles (RG_TH 16) takes it; any other value said
// and ignored (audit 2026-11-12 #8)
int moe_rg_tm_want() const {
  static const int env = [] {
    if (!getenv("ARC_MOE_RG_TM")) return 0;
    const int v = atoi(getenv("ARC_MOE_RG_TM"));
    if (v == 16 || v == 32 || v == 64) return v;
    zlog::eprintf("inferzero: ARC_MOE_RG_TM=%d ignored (16, 32 or 64)\n", v);
    return 0;
  }();
  const int v = env ? env : gemm_defaults().moe_rg_tm;
  return (v == 32 || v == 64) && !cl_.sg8 && moe_rg_th() == 16 && moe_rgx_on() ? v : 16;
}
bool moe_rg_layer_ok(const Layer& L) const {
  for (int i = 0; i < 3; ++i)
    if (!moe_rg_type(L.ex_type[i])) return false;
  return true;
}
// Experts of a prompt chunk through zero/kernels/decode.cl moe_rg (the int8 GEMM of zero/kernels/gemm.cl on the raw rows,
// decoded in registers): part 0 = gate, then up with the fused SwiGLU into mh_; part 2 = down, routing-weighted,
// into my_. All the chunk's tiles in one launch per matrix (work-groups past the tile count exit at once).
// (ExpertRg: its tile work-groups and -DRG_IMUL from the plan)
void moe_rg(Layer& L, int part, int Mp, const gemm::ExpertParams& x) {
  const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert;
  const std::string xd = xc_ ? " -DXCACHE" : "";
  for (int i = part; i < (part == 0 ? 2 : 3); ++i) {
    const std::string imul = x.rg_imul ? " -DRG_IMUL" : "";
    // (Inkling, I1.7 step 4: the up pass, which applies the activation, with situ and the gate-up scales)
    const bool ink_up = hp.inkling && i == 1;
    // (ARC_MOE_RG_XMX, zero/xe2/engine_moe_xw.h: the XMX form for this type; at its first use checked against k)
    const std::string xdefs = rgx_defs(L, i);
    // (a two-pass model, 2026-12-08: both passes in one launch, -DRG_Q2A / -DRG_Q2S, decode_moe.cl; not the 8-lane XMX
    //  form's. And Flash Next's silu(gate) x up in the up pass's store (accumulate 2), moe_gelu_mul's product: bit for
    //  bit the two launches a pass and the product's launch, 7 launches a layer -> 3. ARC_MOE_RG_FOLD=1, opt-in: the
    //  laptop's 125H (DP4a, Qwen4 UD-IQ4_XS, pp512) took 829 -> 1,764 ms in its IQ4_XS gate / up with it, 200 -> 80
    //  launches; the XMX form (0 scratch messages, ocloc 26.40, bmg-g21 / ptl-h) for the B-series to measure.
    //  Not Q4_K / Q5_K: their folded DP4a form, the first-use check's reference for the XMX form, spills 34-37 scratch
    //  messages on ptl-h (ocloc 26.40; 0 on mtl-h / arl-h / dg2-g10 / bmg-g21), and DP4a gains nothing from the fold.
    //  (A first version's activation sum was named ps, shadowing the pass index: res[ps] out of bounds, 68-168 scratch
    //  messages on every kind, and the laptop's GPU was reset (device lost) in that folded Q4_K check, 2026-12-08;
    //  fixed in the Researcher's review))
    //  ARC_MOE_RG_FOLD=0 / 1, else the kind's default: gemm::KindEntry::moe_rg_fold, on the B-series since 2026-12-08
    static const int fold_sw = getenv("ARC_MOE_RG_FOLD") ? (atoi(getenv("ARC_MOE_RG_FOLD")) != 0 ? 1 : 0) : -1;
    const bool fold_env = fold_sw >= 0 ? fold_sw == 1 : gemm_defaults().moe_rg_fold;
    const bool q2two = q2_ && q2mm_ && !(cur_T_ > 8 && ov_1pass_moe_on());
    const bool kq = L.ex_type[i] == GGML_Q4_K || L.ex_type[i] == GGML_Q5_K;
    const bool fold = q2two && fold_env && !(cl_.sg8 && !xdefs.empty()) && (!kq || (!cl_.sg8 && moe_q2a_kq_on()));
    const bool fold_mul = fold && i == 1 && !hp.gemma && !hp.inkling;
    const std::string fold_defs =
        fold ? " -DRG_Q2A=" + std::to_string(i == 2 ? q2m_hq_ : q2_aq_) +
                   " -DRG_Q2S=" + std::to_string((i == 2 ? q2m_sc_ : q2_sc_) / 4)
             : std::string();
    // (the tile's slots a half-pass: gemm::KindEntry::moe_rg_th, ARC_MOE_RG_TH=8 / 16; the SG8 form's tile is whole)
    const int th = moe_rg_th();
    const std::string th_defs = th != 16 ? " -DRG_TH=" + std::to_string(th) : std::string();
    const std::string rg_defs = "-DMOE_RG -DQT=" + std::to_string(L.ex_type[i]) + xd + imul +
                                (ink_up ? ink_situ_defs() : std::string()) + fold_defs + th_defs;
    const std::string rg_opts = "-cl-intel-256-GRF-per-thread " + rg_defs;
    // (the DP4a form at 128 registers: gemm::GpuDefaults::moe_rg_grf128, Lunar Lake; ARC_MOE_RG_GRF=128 / 256 on any
    //  kind. The XMX form below keeps 256; so do the folded passes and Inkling's up pass by default, not checked at 128)
    static const int rg_grf_e = getenv("ARC_MOE_RG_GRF") ? atoi(getenv("ARC_MOE_RG_GRF")) : 0;
    const bool rg128 = rg_grf_e == 128 || (rg_grf_e != 256 && gemm_defaults().moe_rg_grf128 && !fold && !ink_up);
    cl_kernel k = kernel("decode", rg128 ? rg_defs : rg_opts, "moe_rg");
    // (ARC_MOE_RG_TM: the XMX form in tiles of x.rg_tm slots, over moe_scan's second list; the DP4a form, the first-use
    //  check's reference, keeps the 16-slot tiles: the same slots, each with the same steps, so the same bytes)
    const bool tm2 = x.rg_tm != 16;
    // (Spec 0003 Track A: ocloc 26.40 bmg-g21 verified 0 spills at 128 GRF for unfolded Q4_K/Q5_K and folded Q4_K with
    //  SLM+ABSUM; folded Q5_K (5 spills at 128) and Q6_K XMX (183/354 spills at 128) take 256 GRF with 0 spills)
    const bool use_slm_kq = (kq || L.ex_type[i] == GGML_Q4_0 || L.ex_type[i] == GGML_Q5_0X || L.ex_type[i] == GGML_Q6_0) &&
                            !cl_.sg8 && moe_rg_slm_kq_on();
    const bool use_absum = kq && !cl_.sg8 && moe_msum_on() && (i == 2 ? msum_ != nullptr : absum_ != nullptr);
    const int Fp = hp.n_ff_exp_pad;
    const std::string x_extra =
        (use_slm_kq ? std::string(" -DRG_SLM_KQ") : std::string()) +
        (use_absum ? " -DRG_ABSUM=" + std::to_string(i == 2 ? 2 : 1) +
                         (fold ? " -DRG_Q2B=" + std::to_string(i == 2 ? (size_t)slots_ * (Fp / 16) : q2_ab_ / 2)
                               : std::string())
                   : std::string());
    // (Spec 0003 Track A/B: ocloc 26.40 bmg-g21 verified 0 spills at 128 GRF for unfolded Q4_K/Q5_K, folded Q4_K with
    //  SLM+ABSUM, and folded/unfolded Q4_0 / Q5_0 / Q5_0X / Q6_0; folded Q5_K and Q6_K XMX take 256 GRF with 0 spills)
    const bool per32_128 = L.ex_type[i] == GGML_Q6_0 || L.ex_type[i] == GGML_Q5_0X || L.ex_type[i] == GGML_Q5_0 ||
                           L.ex_type[i] == GGML_Q4_0;
    const bool rgx_fits128 = L.ex_type[i] != GGML_Q6_K && (!fold || (L.ex_type[i] == GGML_Q4_K && use_absum) || per32_128);
    const bool rgx128 = rg_grf_e == 128 || (rg_grf_e != 256 && zrt::bmg_g21() && rgx_fits128 && !tm2 && !ink_up);
    cl_kernel kx = xdefs.empty()
                     ? nullptr
                     : rgx_kernel(rgx_key(L, i), (rgx128 ? rg_defs : rg_opts) + xdefs + x_extra +
                                                     (tm2 ? " -DRG_TM=" + std::to_string(x.rg_tm) : std::string()));
    const bool x_check = kx && rgx_state_[rgx_key(L, i)] == 0;
    // (Flash Next: h rows of Fp = 768 for F = 640 values; the down projection's rows padded to Fp with zeros)
    int N = i == 2 ? E : F, K = i == 2 ? Fp : E, M = i == 2 ? slots_ : Mp, ldc = i == 2 ? E : Fp,
        acc = i == 1 ? 2 : 0, ne = NE,
        um = i == 2 ? 0 : 1, us = i == 2 ? 1 : 0;
    int kv = i == 2 ? F : K;
    // (two-pass mode: the matrix on the values, then on their residual, added; the up projection into mh2_ and
    //  the GELU product after both)
    const int passes = q2two && !fold ? 2 : 1;
    for (int ps = 0; ps < passes; ++ps) {
      cl_mem a = i == 2 ? (ps ? from(mhq_, q2m_hq_) : mhq_) : (ps ? from(aq_, q2_aq_) : aq_);
      cl_mem as = i == 2 ? (ps ? from(mhsc_, q2m_sc_) : mhsc_) : (ps ? from(asc_, q2_sc_) : asc_);
      cl_mem ab = use_absum ? (i == 2 ? (ps ? from(msum_, (size_t)slots_ * (Fp / 16) * 2) : msum_)
                                      : (ps ? from(absum_, q2_ab_) : absum_))
                            : nullptr;
      cl_mem c = i == 2 ? my_ : (q2two && i == 1 && !fold_mul ? mh2_ : mh_);
      int ac = fold_mul ? 2 : q2two ? ps : acc;
      // (ARC_MOE_RG_XEMU, the DPAS emulated: a launch per 16 experts, tstart from the group's first entry, so a test's
      //  slow launch stays far below the driver's timeout; the laptop's GPU was reset in one whole-chunk emulated launch,
      //  2026-12-08. The same tiles and sums: the same results)
      const int eg = rgx_emu() ? 16 : ne;
      auto launch = [&](cl_kernel kk, cl_mem cc) {
        const bool big = tm2 && kk == kx;  // (the XMX form at RG_TM: its own tiles)
        cl_mem tl = big ? mtiles2_ : mtiles_, tst = big ? mtstart2_ : mtstart_;
        const size_t ny = x.rg_ny > 0 ? (size_t)x.rg_ny : big ? x.rg_max_tiles : x.max_tiles;
        for (int e0 = 0; e0 < ne; e0 += eg) {
          cl_mem ts = e0 ? from(tst, (size_t)e0 * sizeof(int)) : tst;
          int ng = std::min(eg, ne - e0);
          if (xc_)
            set_args(kk, 0, xc_->xtab[L.il], N, K, tabs_, a, as, cc, M, ldc, ac, tl, ts, ng, stok_, um, swt_, us,
                     kv, xc_->xtab[L.il], xoff(L, i));
          else
            set_args(kk, 0, L.ex_q[i], N, K, tabs_, a, as, cc, M, ldc, ac, tl, ts, ng, stok_, um, swt_, us, kv);
          if (use_absum && kk == kx) set_args(kk, xc_ ? 20 : 18, ab);
          if (ink_up) set_last_arg(kk, ink_esc_gu(L.il));  // (-DMOE_SITU: the last argument)
          size_t gws[2] = {(size_t)N, ny}, lws[2] = {16, 1};
          // (--prof: this launch's experts from the chunk's counts, in its own tiles; both passes where folded; on XMX
          //  when it is the XMX form)
          const ProfX p = prof_x(big ? x.rg_tm : x.tm, e0, e0 + ng);
          if (p.known)
            launch_bytes(prof_x_bytes(p, N, K, (uint64_t)(K / 256) * gguf_sb_bytes(L.ex_type[i]), ac, fold ? 2 : 1),
                         prof_x_ops(p, N, K, fold ? 2 : 1), kk == kx);
          run(i == 2 ? "moe_down" : "moe_gateup", kk, 2, gws, lws);
        }
      };
      if (x_check && ps == 0) {
        // (c whole: a row per slot (gate / up mh_ / mh2_, down my_), slots_ x ldc floats, engine_alloc.h)
        rgx_first_use(rgx_key(L, i), c, (size_t)slots_ * ldc * 4, k, kx, launch);
      } else {
        launch(kx && rgx_state_[rgx_key(L, i)] == 1 ? kx : k, c);
      }
    }
    if (q2two && i == 1 && !fold_mul) {
      cl_kernel g = kernel("moe", "-DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(hp.n_expert_used) + " -DTM=16" +
                                      (hp.gemma ? "" : " -DSILU"),  // (Flash Next's precise mode: silu(gate) * up)
                           "moe_gelu_mul");
      int ld = Fp, fv = F;
      set_args(g, 0, mh_, mh2_, ld, fv);
      size_t gws[2] = {(size_t)Fp, (size_t)cur_T_ * hp.n_expert_used};  // (the pass's slots: T x NU rows)
      launch_bytes(3ull * cur_T_ * hp.n_expert_used * F * 4);  // (--prof: gate and up read, their product written)
      run("moe_gateup", g, 2, gws, nullptr);
    }
  }
}
// Experts of a prompt chunk through the int8 GEMM: part 0 = gate + up (h = silu(x Wg^T) * x Wu^T into mh_),
// part 2 = down (routing-weighted into my_). Per group of moe_group_ experts: decode to W8, then one GEMM over
// the group's slot tiles (tiles per expert from moe_scan's tstart).
// (ExpertGemm: the work-group's column groups and tile rows and NVFP4's fold from the plan)
void moe_gemm(Layer& L, int part, int Mp, const gemm::ExpertParams& x) {
  const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert, G = moe_group_, Fp = hp.n_ff_exp_pad;
  for (int i = part; i < (part == 0 ? 2 : 3); ++i) {
    // (Inkling's down: K = Fp, the padded rows as the per-tile down reads them; ARC_INK_MOE_GEMM only, other models'
    //  down projections take this path only where Fp == F)
    const int N = i == 2 ? E : F, K = i == 2 ? (hp.inkling ? Fp : F) : E;
    const size_t eb = (size_t)N * (K / 256) * raw_padded_sb_bytes(L.ex_type[i]);  // raw bytes per expert
    if (L.ex_sub[i].empty() && !xc_) {
      const size_t total = NE * eb + kRawSlack;  // (upload_padded: the superblocks + the slack)
      for (int e0 = 0; e0 < NE; e0 += G) {
        cl_buffer_region reg{e0 * eb, std::min(total - e0 * eb, G * eb + kRawSlack)};
        cl_int err;
        L.ex_sub[i].push_back(clCreateSubBuffer(L.ex_q[i], CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err));
        CL_CHECK(err);
        mems_.push_back(L.ex_sub[i].back());
      }
    }
    const bool ink_up = hp.inkling && i == 1;  // (Inkling: the up pass with situ and the gate-up scales)
    // (per-32 types: the Q8_0 form, ARC_INK_MOE_GEMM only; NVFP4 there exact per 16, the Q8_16 form (gemm.cl QTYPE
    //  9, decode.cl -DW8_NV16), as the per-tile kernels read it, from the expert cache; ARC_NVFP4_FOLD=1 folded per 32)
    const bool nv16g = xc_ && hp.inkling && L.ex_type[i] == GGML_NVFP4 && !x.nv_fold;
    // (x.q2dn: a two-pass model's Q4_K / Q5_K down with its mins, layout 103, on DP4a tiles)
    const bool dmin = x.q2dn && i == 2;
    const int gqt = nv16g ? 9 : dmin ? 100 + w8_variant_mins(L.ex_type[i]) : moe_gemm_qtype(L.ex_type[i]);
    // (the native forms ARC_INK_MOE_GEMM brings, Q8_0 (8) and Q8_16 (9), on DP4a tiles: gemm_x8.cl (8-lane XMX,
    //  ARC_MOE_X8) takes W8 and H8 layouts only and stops with an #error for them, and the XMX start check
    //  (xmx_check) covers no Q8_16 tile; the Researcher's review of ink-moe-gemm-r. An XMX GPU says it once)
    const bool native = gqt < 100;
    // (16 lanes, 2026-12-02: the Q8_0 form (8) on XMX only where xmx_check passed its tile, moe_q8_xmx_ok_; Q8_16 (9)
    //  never, it has no XMX form (moe_gemm_kernel stops if asked))
    const bool q8_dp4a = gqt == 8 && !moe_q8_xmx_ok_;
    const bool xmx_would = cl_.sg8 ? xmx_ && moe_x8_ok_ && moe_x8_env() : xmx_ && (gqt == 9 || q8_dp4a);
    static std::atomic<bool> dp4a_said{false};  // (once a process, the Researcher's review)
    if (native && xmx_would && !dp4a_said.exchange(true))
      LOG_INF("inferzero: Inkling's %s expert tiles: DP4a on this GPU (%s)\n", cl_.sg8 ? "Q8_0 / Q8_16" : gqt == 9 ? "Q8_16" : "Q8_0",
              cl_.sg8 ? "8-lane XMX has no native-type tile"
              : gqt == 9 ? "Q8_16 has no XMX tile"
                         : "the XMX start check did not pass the Q8_0 tile");
    // (and Inkling's up pass only where xmx_check passed its situ form, moe_situ_xmx_ok_)
    const bool situ_dp4a = ink_up && !moe_situ_xmx_ok_;
    const int gxmx = dmin || situ_dp4a || (native && (cl_.sg8 || gqt == 9 || q8_dp4a)) ? 0 : -1;
    // (ARC_MOE_XW8: the wide 8-lane XMX tile, its own launch shape: XW_NC column groups a sub-group, XW_WGX sub-groups
    //  side by side)
    int xnc = 0, xwg = 0;
    const bool xw8 = !ink_up && moe_xw8_shape(gqt, N, xnc, xwg, gxmx);
    cl_kernel k = xw8 ? moe_xw8_kernel(gqt, xnc, xwg) : moe_gemm_kernel(gqt, gxmx, ink_up);
    // tile work-groups per launch: about the average tile count of a group (more loop over the tiles)
    // (the plan's column groups (ARC_MOE_CG, the kind's entry) where they divide this matrix's rows, else 1; its tile
    //  rows (ARC_MOE_WY) as planned)
    const int mcg = x.cg, mwy = x.wy;
    const int cg = N % (16 * mcg) == 0 ? mcg : 1;
    const size_t ny = (std::max<size_t>(64, (size_t)cur_T_ * hp.n_expert_used / 16 / (NE / G) + G) + mwy - 1) / mwy * mwy;
    for (int e0 = 0; e0 < NE; e0 += G) {
      if (xc_)
        decode_w8_x(L, i, e0, G, N, K, nv16g ? " -DW8_NV16" : dmin ? " -DW8_MINS" : "");
      else
        decode_w8(L.ex_sub[i][e0 / G], L.ex_type[i], G * N, K, moe_wq_, moe_wh_, false, dmin);
      // (gate / up: h rows of Fp, as the per-tile kernels and moe_rg write them; Fp = F unless the experts are padded)
      int M = i == 2 ? slots_ : Mp, NN = N, KK = K, ldc = i == 2 ? N : Fp, e1 = e0 + G, um = i == 2 ? 0 : 1,
          us = i == 2 ? 1 : 0;
      // (x.q2gemm, a two-pass model's gate / up (its down stays on moe_rg, plan_experts): the GEMM on the values, then
      //  on their residual (the quantizer's second rows, q2_aq_), added; the up projection into mh2_ and silu(gate) x up
      //  after both, as moe_rg does)
      if (x.q2gemm && i == 2 && !x.q2dn) throw std::logic_error("moe_gemm: a two-pass model's down projection (moe_rg's)");
      for (int ps = 0; ps < (x.q2gemm ? 2 : 1); ++ps) {
        // (the down's second pass: the residual rows moe_quant wrote at q2m_hq_ / q2m_sc_, and their sums)
        cl_mem a = i == 2 ? (ps ? from(mhq_, q2m_hq_) : mhq_) : ps ? from(aq_, q2_aq_) : aq_;
        cl_mem as = i == 2 ? (ps ? from(mhsc_, q2m_sc_) : mhsc_) : ps ? from(asc_, q2_sc_) : asc_;
        cl_mem ab = dmin ? (ps ? from(msum_, (size_t)slots_ * (Fp / 16) * 2) : msum_) : absum_;
        cl_mem c = i == 2 ? my_ : (x.q2gemm && i == 1 ? mh2_ : mh_);
        int acc = x.q2gemm ? ps : i == 1 ? 2 : 0;
        set_args(k, 0, moe_wq_, moe_wh_, a, as, ab, c, M, NN, KK, ldc, acc, mtiles_, mtstart_, e0, e1, stok_, um,
                 swt_, us);
        if (ink_up) set_last_arg(k, ink_esc_gu(L.il));  // (gemm.cl -DMOE_SITU: the last argument, 19)
        size_t gws[2] = {(size_t)N, ny}, lws[2] = {16 * (size_t)cg, (size_t)mwy};
        if (xw8) gws[0] = (size_t)N / (16 * xnc) * 8, lws[0] = 8 * (size_t)xwg;
        // (--prof: the group's experts from the chunk's counts, their decoded W8 rows (K int8 values and a header per
        //  superblock); on XMX as moe_gemm_kernel picks it, or moe_xw8's wide tiles (ARC_MOE_XW8))
        const ProfX p = prof_x(x.tm, e0, e1);
        if (p.known) {
          const bool gx = gxmx < 0 ? xmx_ : gxmx != 0;
          const bool on_x = xw8 || (cl_.sg8 ? gx && moe_x8_ok_ && moe_x8_env() : gx);
          launch_bytes(prof_x_bytes(p, N, K, (uint64_t)K + (uint64_t)(K / 256) * w8_hdr_bytes(gqt), acc),
                       prof_x_ops(p, N, K), on_x);
        }
        run(i == 2 ? "moe_down" : "moe_gateup", k, 2, gws, lws);
      }
    }
    if (x.q2gemm && i == 1) {
      cl_kernel g = kernel("moe", "-DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(hp.n_expert_used) +
                                      " -DTM=16 -DSILU", "moe_gelu_mul");
      int ld = Fp, fv = F;
      set_args(g, 0, mh_, mh2_, ld, fv);
      size_t gws[2] = {(size_t)Fp, (size_t)cur_T_ * hp.n_expert_used};
      launch_bytes(3ull * cur_T_ * hp.n_expert_used * F * 4);  // (--prof: gate and up read, their product written)
      run("moe_gateup", g, 2, gws, nullptr);  // (counted with gate / up, as moe_rg's product)
    }
  }
}
// moe_gemm's tiles' register file: 128 registers where the kind's entry says so (B-series with DPAS offered:
// zero/gemm/kind_defaults.h), else 256. ARC_MOE_GRF=128 / 256 decides on any GPU. Moved from zero/xe2/engine_xe2.h
// (xe2_moe_grf), 2026-12-05. (One test-only change with it: ARC_NO_SG8=1 on an Alchemist card offering DPAS got 128
// from the traits before; its kind gives 256, as for the dense entries)
// (qtype / xmx16: the 16-lane XMX tile of that layout, which takes 256 where it spills at 128: xmx_fits128 in
//  zero/gemm/layer.h, the tiles 14 and 100. -1 / false: the kind's choice alone)
std::string moe_gemm_grf(int qtype = -1, bool xmx16 = false) const {
  static const char* e = getenv("ARC_MOE_GRF");  // (read once)
  const bool grf128 = e ? std::string(e) == "128"
                        : gemm_defaults().moe_grf128 && !(xmx16 && qtype >= 0 && !xmx_fits128(qtype, true, true));
  return xe2_ && grf128 ? std::string() : std::string(kGrf256);
}
// ARC_MOE_XW8=1 (zero/engine_setup.h moe_xw8_env, zero/kernels/moe_xw8.cl): the expert tiles of W8 layout 100 / 101 on
// 8-lane XMX with the wide tile, where XMX is on and its start check passed (moe_xw8_ok_). nc: column groups a
// sub-group, 2 for per-32 scales (101), 1 for per-16 (100, whose 2 spill); wgx: 2 column sub-groups a work-group where
// N allows, else 1. False: not here (the other tile kernels, moe_gemm_kernel). xmx: as moe_gemm_kernel's
bool moe_xw8_shape(int qtype, int N, int& nc, int& wgx, int xmx = -1) const {
  if (!cl_.sg8 || !moe_xw8_env() || (qtype != 100 && qtype != 101) || N % 16) return false;
  if (!(xmx < 0 ? (xmx_ || moe_xw8_solo_) && moe_xw8_ok_ : xmx != 0)) return false;
  nc = qtype == 101 && N % 32 == 0 && moe_xw8_cols() != 16 ? 2 : 1;  // (=16: NC 1 for both)
  wgx = N % (16 * nc * 2) == 0 ? 2 : 1;
  return true;
}
// (256 registers whatever the kind's entry says: its forms are spill-free there only; the weights' next chunk
//  prefetched (XW_PF 1, no value changes); ARC_XMX_TRY=2 / 3 (or ARC_MOE_XW8_TEST=2 / 3) its DP4a stand-ins, as
//  moe_gemm_kernel's)
cl_kernel moe_xw8_kernel(int qtype, int nc, int wgx) {
  static const int t = moe_xw8_test() ? moe_xw8_test() : getenv("ARC_XMX_TRY") ? atoi(getenv("ARC_XMX_TRY")) : 0;
  return kernel("mxw8", std::string(kGrf256) + "-DACT32 -DQTYPE=" + std::to_string(qtype) + " -DXW_NC=" +
                            std::to_string(nc) + " -DXW_WGX=" + std::to_string(wgx) + " -DXW_PF=1" +
                            (t == 2 ? " -DXW_EMU" : t == 3 ? " -DXW_EMU -DDBG_NOBCAST" : ""),
                "moe_xw8");
}
// the mixture-of-experts prompt GEMM over slot tiles (gemm.cl MOE_TILES; W8 layouts 100..103, per-32 scales)
// (situ: Inkling 2's up pass, gemm.cl -DMOE_SITU with the gate-up scales as the last argument, I1.7 step 4)
// (8-lane GPUs, Alchemist and the 140T: gemm_x8.cl -DMOE_TILES with ARC_MOE_X8=1, where XMX is on and its tile
//  checks passed (moe_x8_ok_, xmx_check); ARC_XMX_TRY=2 / 3 its DP4a stand-ins, as gemm_kernel's)
cl_kernel moe_gemm_kernel(int qtype, int xmx = -1, bool situ = false) {
  // (Q8_16, NVFP4 exact per 16 (QTYPE 9), has no XMX tile form and no XMX check: never on XMX (engine_moe.h asks
  //  for it with xmx 0); asked for there, a bug: stop rather than run an unchecked tile)
  if (qtype == 9 && (xmx < 0 ? xmx_ : xmx != 0))
    throw std::logic_error("moe_gemm_kernel: the Q8_16 expert tile (QTYPE 9) asked for on XMX, which has no form of it");
  if (cl_.sg8 && (xmx < 0 ? xmx_ && moe_x8_ok_ : xmx != 0) && moe_x8_env()) {
    static const int t = getenv("ARC_XMX_TRY") ? atoi(getenv("ARC_XMX_TRY")) : 0;
    return kernel("x8", moe_gemm_grf() + "-DACT32 -DMOE_TILES -DQTYPE=" + std::to_string(qtype) +
                            (t == 2 ? " -DX8_EMU" : t == 3 ? " -DX8_EMU -DDBG_NOBCAST" : "") +
                            (moe_dpasw_on() ? " -DX8_DPASW" : "") + (situ ? ink_situ_defs() : std::string()),
                  "gemm_x8");
  }
  return kernel("gemm", moe_gemm_grf(qtype, (xmx < 0 ? xmx_ : xmx != 0) && !cl_.sg8) + "-DACT32 -DMOE_TILES -DQTYPE=" + std::to_string(qtype) +
                            ((xmx < 0 ? xmx_ : xmx != 0) && !cl_.sg8 ? xmx_defs() : "") +  // (8-lane GPUs: DP4a, gemm_x8 has no tiles)
                            (situ ? ink_situ_defs() : std::string()),
                "gemm");
}

// The switches and their defaults per GPU kind, and the presets (docs/xe2-tuning.md). Despite the folder's name, this
// file is not for Xe2 only: it holds every kind's measured choices, each in a section of its own:
// - GPUs with XMX (Xe2 / Xe3: Arc B580, Pro B60 / B70 / B65, and the iGPUs with it: Lunar Lake, Panther Lake, Arrow
//   Lake H): the xe2_ switches, on for every GPU that offers XMX (discrete cards, one or the multi-GPU shards, and
//   those iGPUs). Only discrete B60s / B70s have measured most of these defaults. ARC_XMX_TRY turns them on anywhere,
//   for the tests of the switches themselves;
// - the Arc 140T preset (iGPUs with 8-lane DPAS), Alchemist's 8-lane rules (A770 / A750 / A580), the Data Center GPU
//   Max (Xe-HPC);
// - iGPUs without XMX: H8 on DP4a for Xe-LPG (the Core Ultra 5 125H, Arrow Lake-S). Xe-LP (Iris Xe / UHD, e.g.
//   Raptor Lake) is named only where a rule leaves it out, unmeasured there.
// A kind no rule names keeps the engine's defaults: every kernel built and launched exactly as without this file
// (xe2_ false: the GEMM keeps 256 registers per thread, one column group per work-group, the GEMV its default register
// file). A part of class Engine (zero/engine.h), included inside the class body like zero/mgpu/engine_tp_shard.h: not
// a header of its own. The shared GEMM layer replaces this file with one catalog per GPU kind (docs/design-shared-gemm.md
// section 6, step 4).

  bool xe2_ = false;  // (set before the XMX check: the GPU offers XMX, or ARC_XMX_TRY)
  // ---- the Arc 140T preset (iGPUs with 8-lane DPAS, weights decoded just in time; issue #5, 2026-11-08). A 140T's 27B
  // prompt with XMX + H8 + 32 tokens per sub-group + 2 column groups + the default register file, against DP4a:
  // 512 tokens 154-159 / 154, 2K 221 / 180, 8K 230-232 / 184-186 tok/s; KL against DP4a 0.00154. Per GEMM: chunks
  // of 512+ tokens (a multiple of 32) on weights decoded just in time take it; shorter chunks and resident weights the
  // DP4a default (256 registers: DP4a spills with 128). The start-time check runs its kernels too. ARC_140T=0: off;
  // ARC_140T=1 with ARC_XMX_TRY=2: on the 125H with DP4a standing in for DPAS (tests)
  bool p140_ = false;
  // (p140_res_: the weights resident in W8 for the chunks below kP140Min, and those of kP140Min+ still decoded just in
  //  time from the raw rows into the staging (an A770's 4B: 128 tokens 1,197 just in time against 2,381 resident, 4K
  //  5,028 against 3,325). ARC_140T_RES=1, engine_setup.h plan_weights)
  bool p140_res_ = false;
  // (from kP140Min tokens XMX takes a chunk; with p140_res_ from kP140MinRes, where the resident DP4a GEMM stops being
  //  faster: an A770, 3 runs each, XMX against resident DP4a, 4B 640 tokens 3,101 / 3,208, 768 3,395 / 3,282; 9B 640
  //  1,757 / 1,847, 768 2,035 / 1,872. ARC_140T_MIN=n: from n)
  static constexpr int kP140Min = 512, kP140MinRes = 768;
  static int p140_min(bool res) {
    static const int e = getenv("ARC_140T_MIN") ? atoi(getenv("ARC_140T_MIN")) : 0;
    return e > 0 ? e : res ? kP140MinRes : kP140Min;
  }
  bool p140_take(const GpuWeight& w, int Mp) const {
    return p140_ && (!w.wq || p140_res_) && w.gemm_qtype >= 100 && w.gemm_qtype <= 103 && Mp >= p140_min(p140_res_) && Mp % 32 == 0 && w.N % 32 == 0;
  }
  // ---- Inkling 2 on Alchemist (discrete, 8-lane XMX: A770 / A750 / A580), 2026-12-02: ARC_INK_ATTN_PP, ARC_INK_ATTN_DEC,
  // ARC_INK_DOWN_TILE, ARC_INK_CTRL_TILE, ARC_MOE_GU2 and ARC_INK_MOE_GEMM on by default, each as its =1 (#117: two A770s,
  // pp4096 / tg128, defaults against the six on: lact-lab, Windows, UD-IQ4_XS 252 / 10.7 -> 836 / 18.5; casteng, Linux,
  // GSQ IQ3_S 312 / 11.8 -> 868 / 23.6). =0 turns each off.
  // (2026-12-02, after the B70 below: ARC_MOE_GU2 there back to the iGPUs' rule, chunks of up to 8 rows: in prompt chunks
  //  the per-tile form with it was 6 % slower on the B70, and the A770 owners only ran it on)
  // (the kind of card decides, the driver offering DPAS (cl_.xmx), not the start-up speed check's pick (xmx_): until
  //  2026-12-12 an A770 whose check chose DP4a for the dense GEMMs had all six off, pp4096 300 / tg128 25.3 tok/s
  //  against 954 / 27.2 with them on, GSQ IQ3_S (skipzx-lab, #125). None of the six needs the XMX GEMM)
  bool ink_alch() const { return hp.inkling && cl_.sg8 && cl_.xmx && !zrt::integrated(); }
  // ---- Inkling 2 on B-series (discrete, 16-lane XMX: B580, Pro B50 / B60 / B70 / B65), 2026-12-02: ARC_INK_ATTN_PP,
  // ARC_INK_ATTN_DEC, ARC_INK_CTRL_TILE and ARC_INK_MOE_GEMM on by default (#117, hb12za45b-collab's Pro B70, Linux,
  // Inkling Q4_K, release 2026.12.01.03, pp4096 / tg128: defaults 448 / 17.3 -> the four 1,062 / 39.4; at 32K 527 /
  // 29.8. Each alone: PP 657 / 17.3, DEC 448 / 39.6, CTRL 474 / 17.3, MOE_GEMM 562 / 17.2). ARC_INK_DOWN_TILE (neutral)
  // and ARC_MOE_GU2 (-6 % prompt) stay off there. =0 turns each off
  bool ink_bseries() const { return hp.inkling && !cl_.sg8 && cl_.xmx && !zrt::integrated(); }  // (as ink_alch)
  // (the four switches above on: either discrete kind)
  bool ink_disc4() const { return ink_alch() || ink_bseries(); }
  const char* ink_kind() const { return ink_alch() ? "Alchemist" : ink_bseries() ? "B-series" : "an integrated GPU"; }
  // ---- H8 + 4 column groups by default on discrete cards with 16-lane XMX, for the Qwen dense models (issue #4,
  // 2026-11-08, a Pro B60, 27B, package d980970: 512 tokens 615 -> 677 tok/s, 4K 766 -> 1,024, 16K 706 -> 937; KL
  // against the default path 0.00154, max 0.064). Not for MoE models (the 35B: H8 -1 %), Gemma or Flash Next (never
  // measured with H8 on a B60), nor two-pass models. Off again if XMX does not pass its check. ARC_H8=0: off
  bool h8_auto_ = false;
  // (iGPUs with 16-lane XMX too since 2026-11-17, Panther Lake's Arc B390 (gee456, issue #1, release .07): the 27B's 4K
  //  prompt 258-268 -> 546-560 tok/s with H8 on the wide-tile GEMM (gemm_xw, which follows h8_auto_), KL against the
  //  plain XMX path 0.00175 (with attn_fx). There the 4-wide work-groups stay 1 (no gain measured), the decoded weights
  //  just in time (RAM is the GPU's memory), the GEMV rules off (generation 5.81 -> 4.40 tok/s with them). The 125H
  //  (no XMX) and the 140T (8 lanes, its own preset) never take it)
  // ---- attn_fa's q heads per sub-group on Xe-LPG iGPUs without XMX (Meteor Lake, Arrow Lake-S), 2026-12-02: 2, not 4.
  // At 4 the 64 output floats a lane take half the 32-byte register file, and the laptop's driver (9175) spilled Flash
  // Next's precise-mode forms 3,296 (-DFA_QSA) and 3,456 bytes (-DFA_QSA_SPLIT); at 2, 0 (3: 448 in the split form).
  // Each head's arithmetic is the same: Flash Next IQ3_S's golden base / short D8DCE90B20FFE6D6 / F67B1D15B4D02D71 at
  // 4, 3 and 2. Laptop, A B B A: the 4K prompt's attention 4,714 / 5,448 ms at 4, 4,875 / 4,874 at 2; generation 8.76
  // -> 8.80 / 8.91 tok/s. Other kinds keep 4 (64-byte registers on Xe2 hold it; Alchemist and the 140T spill 2.6 KB under
  // Linux too: their owners' scans and timings first). ARC_ATTN_FA_GQ=n sets the cap on any GPU.
  // (the kind's entry since 2026-12-05: zero/gemm/kind_defaults.h KindAttn fa_gq_nodpas, 2 on Xe-LPG (Meteor Lake, Arrow
  //  Lake: 0x7Dxx) without DPAS, else 4; read by the attention plan, zero/gemm/attn_plan.h)
  // ---- the fused H8 norms' rotation in form 2 (ops.cl h8n_rotate, -DH8N_FORM=2) for blocks of 1,024 on the kinds with
  // 8-lane sub-groups: Alchemist, the Arc 140T and Xe-LPG (Xe-LPG with H8 since 2026-12-02, the others since
  // 2026-12-04). There form 0 spills: Alchemist and the 140T reported 1.3-1.5 KB a thread for rmsnorm_h8r,
  // gated_norm_h8r and attn_gate_h8r (#117, Linux 26.35 / 26.40); ocloc 26.40 gives form 0 37-50 scratch messages on
  // dg2-g10, arl-h and mtl-h, form 2 none. The forms write the same int8 words and scale bit for bit (the same
  // rotation and amax; form 2 only passes the rotated floats through local memory). The laptop's 9B (HB 1,024), 4K
  // prompt, A B B A with --prof: the norm + h8_act 367-369 ms in form 0, 358-362 in form 2. The B-series and Lunar
  // Lake (16-lane sub-groups only) keep form 0, which does not spill there and takes ~20 % fewer instructions; blocks
  // of 512 keep form 0 everywhere. ARC_H8N_FORM=0 / 1 / 2 sets the form on any GPU
  bool xe2_h8n_form2(int hb) const { return hb >= 1024 && (cl_.sg8 || h8_dp4a_); }
  // ---- attn_fx with the query read again each span (-DFX_QRE, ARC_ATTN_FX_QRE), 2026-12-04: off on every kind until
  // a B60 / B70 A B B A on Windows. The Windows drivers spill the default form 2.2-2.5 KB a thread on the B60, B70 and
  // B390 (#98, #1; Linux reports 0): with the compiler of driver 32.0.101.9175 (tools/kernel_isa.ps1 -DriverIgc) the
  // HD 256 forms (16 x 2 and 32 x 1) have 158 / 158 / 165 scratch messages on bmg-g21 / bmg-g31 / ptl-h (Windows
  // oneAPI ocloc 26.24: 167-170; Linux ocloc 26.40: 0), FX_QRE 0 on all three; HD 128 0 in both forms.
  // The same bytes into the same DPAS, so the same output; the start-up check against attn_q8 runs on the form. Its
  // cost: q's slices read from L1 each span instead of held (a B70 measured an earlier re-read form slower, 4K
  // attention 64 -> 96 ms, before the spill was known). ARC_ATTN_FX_QRE=1 / 0 sets it on any GPU
  // (the kind's entry since 2026-12-05: zero/gemm/kind_defaults.h KindAttn fx_qre, false on every kind)
  // ---- H8 on iGPUs without XMX (DP4a: the Core Ultra 5 125H's Xe-LPG, Arrow Lake-S), every prompt chunk, for the
  // Qwen dense models (2026-11-26, the user: "keep the H8 only rather than this two way path": one path, so a prompt
  // gives the same logits fed whole or resumed from the prompt cache). Measured on the 125H (tok/s, three passes,
  // ARC_H8=0 / 1 alternated):
  //  - 4K prompt: the 4B (W8 resident) 841-867 -> 852-896, the 9B (just in time) 455-461 -> 462-476;
  //  - short prompts cost: 128 tokens 4B 789-804 -> 746-749, 9B 151-153 -> 108-109; the 9B at 512 / 1K / 2K
  //    339-344 / 410-427 / 440-460 -> 287-289 / 382-386 / 434-449 (a just-in-time weight is decoded and rotated again
  //    at every chunk); the 4B's first long prompt after loading rotates its copy in place once (~0.3 s);
  //  - KL against f32 (480 tokens of USAGE.md): 4B 0.01221 (max 5.39: one markdown position the requantized weights
  //    flip) -> 0.00166 (max 0.023); 9B 0.00109 -> 0.00168. Both far inside 0.015.
  // H8's buffers and its float copy of the activations: ~0.02 GiB more on the 4B, 0.24 GiB on the 9B.
  // Not the 27B GSQ-RCO IQ3_S (just in time, IQ3_S): 512 tokens 105-109 -> 98-100, 4K 124-127 -> 124-125, +0.33 GiB.
  // So: decoded weights resident, or just in time with a Q4_K / Q5_K FFN (the types measured, layer 0's gate).
  // Xe-LPG only (zrt::xe_lpg: Meteor Lake, Arrow Lake-S), not Xe-LP (Iris Xe, UHD: #76, #77), unmeasured there and its
  // compiler spills H8's rotation (ocloc 26.40 tgllp: h8r_act at HB=1024 350 scratch messages, none on mtl; the
  // Researcher's audit, 2026-11-26). ARC_H8=0: off; ARC_H8=1 still forces H8 anywhere
  bool h8_dp4a_ = false;
  bool h8_dp4a_wanted() const {
    if (getenv("ARC_H8")) return false;  // (=0 off; =1 H8 as before, which is the same path)
    if (cl_.xmx || !zrt::integrated() || !zrt::xe_lpg() || hp.moe || hp.gemma || hp.hc || hp.qwen3 || hp.ds41 ||
        hp.inkling || !h8_row())
      return false;
    if (w8_resident) return true;
    const GgufTensor* g = f_.find("blk.0.ffn_gate.weight");
    return g && (g->type == GGML_Q4_K || g->type == GGML_Q5_K);
  }
  bool h8_auto_wanted() const {
    if (getenv("ARC_H8") && atoi(getenv("ARC_H8")) == 0) return false;
    return cl_.xmx && !cl_.sg8 && !hp.moe && !hp.gemma && !hp.hc && !hp.qwen3;
  }
  // the H8 GEMM's column groups: 4 with h8_auto_ on a discrete card (unless ARC_GEMM_CG is set), else tile_cg_for (the
  // B390's measured H8 run had 1: iGPUs keep it; audit 2026-11-17)
  int h8_cg_for(int N) const {
    static const bool cg_env = getenv("ARC_GEMM_CG") != nullptr;
    return h8_auto_ && !zrt::integrated() && !cg_env && (N / 16) % 4 == 0 ? 4 : tile_cg_for(N);
  }
  bool p140_wanted() const {  // (w8_resident: the weights resident in W8, a member of Engine)
    const char* e = getenv("ARC_140T");
    if (e && atoi(e) == 0) return false;
    const bool test = e && atoi(e) == 1 && getenv("ARC_XMX_TRY");
    // (also discrete cards with 8-lane DPAS, the Alchemist A-series (A770, A750, A580), by default since 2026-11-16:
    //  the same XMX as the 140T, whose Xe-LPG Plus cores are Alchemist's with XMX. Before, such a card took the plain
    //  gemm_x8 or DP4a, whichever won the start-time speed check (engine_setup.h; on a 140T gemm_x8 was 1.6x slower
    //  than DP4a, issue #5), never H8 on gemm_xw8. Measured on A770s since (an A770's 27B 4K prompt ~1,870-1,965
    //  tok/s, #125, 2026-12-11). The speed check is skipped, as on the 140T.
    //  The start-time checks still turn it off if its kernels differ or do not build)
    // (the models it was measured on: Qwen dense, as h8_auto_; not MoE, Gemma, Flash Next or Qwen3 dense, and not with
    //  ARC_H8_SB=1, whose staged form it does not track. Self audit 2026-11-08)
    return (cl_.xmx || test) && cl_.sg8 && (!w8_resident || p140_res_) && !hp.moe && !hp.gemma && !hp.hc && !hp.qwen3 && h8_row();
  }
  // (the preset would apply but for the resident weights: the reason the log gives, hansong80's A770, issue #35)
  bool p140_off_resident() const {
    const char* e = getenv("ARC_140T");
    return !(e && atoi(e) == 0) && cl_.xmx && cl_.sg8 && w8_resident && !p140_res_ && !hp.moe && !hp.gemma && !hp.hc && !hp.qwen3 &&
           h8_row();
  }

  // the dense prompt GEMM with the default register file (128) instead of 256 registers per thread: more threads per
  // core; on a Pro B60 the 27B's prompt went 450 -> 617 tok/s (issue #4, 2026-11-02). ARC_GEMM_GRF=256 as before.
  // (On the 125H iGPU 128 made the 35B's prompt 3.4x slower: xe2_ is off there, which keeps 256.)
  // (ARC_GEMM_GRF=128 asked for: 128 on any GPU, the 8-lane ones and the DP4a GEMM of iGPUs without the xe2_ switches
  //  too, for their owners' sweeps (bench\igpu_grf_sweep.ps1); the same sums, other occupancy. The 125H's DP4a GEMM
  //  timed 4.7x slower with it, 2026-11-07, so it stays opt-in)
  std::string xe2_gemm_grf() const {
    static const std::string e = getenv("ARC_GEMM_GRF") ? getenv("ARC_GEMM_GRF") : "";
    if (e == "128") return std::string();
    return gemm_grf128() && e != "256" ? std::string() : std::string("-cl-intel-256-GRF-per-thread ");
  }
  // ARC_X8_W=1: gemm_x8.cl -DX8W, one 8-lane sub-group for both halves of a 16-column group (activations loaded once)
  static std::string x8_defs() {
    static const bool w = getenv("ARC_X8_W") && atoi(getenv("ARC_X8_W")) != 0;
    return w ? " -DX8W" : "";
  }
  // (the MoE expert GEMMs' register file, ARC_MOE_GRF: the expert strategy's, moe_gemm_grf in
  //  zero/gemm/strategies/expert.h, with the kind's default in zero/gemm/kind_defaults.h, since 2026-12-05)
  // A Data Center GPU Max (Xe-HPC) takes its own defaults where hibagus's one-stack Max 1550 sweeps measured a gain
  // (issue #48, 2026-11-20, main 03c310a; every winner's logits the same as the defaults'): 27B generation
  // ARC_GVROWS=1 (27.77 -> 29.70 tok/s); 27B prompt ARC_H8_NORM=0, ARC_H8_REUSE=0, ARC_GEMM_XW_PF=2, ARC_GEMM_XW_WGX=8
  // (together 4K 2,645 -> 2,910, +10.0 %). Its experts' defaults (the 35B-A3B's ARC_MOE_GR_GU=4 + ARC_MOE_GR_DN=8,
  // ARC_MOE_GRF=256 + ARC_MOE_CG=4) are its entry's in zero/gemm/kind_defaults.h since 2026-12-05. Each switch set by
  // hand decides as before; other GPUs unchanged. (Kept once per engine: each GPU of a split decides for its own)
  mutable int xehpc_ = -1;
  bool xehpc_on() const {
    if (xehpc_ < 0) xehpc_ = !zrt::integrated() && !cl_.sg8 && zrt::xehpc() ? 1 : 0;
    return xehpc_ == 1;
  }
  // A discrete Battlemage card of the B60's die (BMG-G21: the Pro B60, the B580, the B50), by its PCI device ID
  // (zrt::bmg_g21), not its core count: a Pro B65 is the B70's die (BMG-G31, 0xE222) with the B60's 160 EUs, and keeps
  // the B70's defaults until it is measured. 2026-11-21: its own defaults where two B60s measured them, each
  // bit-identical:
  //  - the prompt GEMM's tile 64 x 32 with 8 column sub-groups a work-group, the 2D form's prefetch 1 chunk ahead
  //    (engine_xw.h xw_tm / xw_nc / xw_wgx / xw_pfd_v): skipzx-lab's phase X (issue #57, Linux, ec99a4a), the 27B
  //    512 / 4K / 32K prompt 1,109.9 / 1,872.5 / 1,619.3 -> 1,171.8 / 1,954.2 / 1,680.0 tok/s (+5.6 / +4.4 / +3.7 %),
  //    logits the same at each, 0.0 % drift; the start check proves the form bit for bit as any other;
  //  (the one-token GEMVs and the draft count go by the thread count instead, xe2_t1280: they depend on how many
  //   threads the GPU has, and the B65, the B70's die with the B60's 160 EUs, measured them as the B60s did)
  // Each switch set by hand still wins.
  mutable int g21_ = -1;
  bool xe2_g21() const {
    if (g21_ < 0) {
      g21_ = !zrt::integrated() && cl_.xmx && !cl_.sg8 && !xehpc_on() && zrt::bmg_g21() ? 1 : 0;
      if (g21_) {
        static std::once_flag said;
        std::call_once(said, [] {
          zlog::eprintf("inferzero: the B60's die (BMG-G21, device 0x%04X): its own prompt tile\n",
                        zrt::pci_device_id());
        });
      }
    }
    return g21_ == 1;
  }
  // The compute runtime's version on Linux, from its CL_DRIVER_VERSION ("26.40.40196": year 26, week 40), as
  // year * 100 + week; 0 when not known (Windows' drivers number themselves otherwise: 32.0.101.x)
  int neo_ver() const {
#ifdef _WIN32
    return 0;
#else
    const size_t bar = cl_.device_id.rfind('|');
    int a = 0, b = 0;
    if (bar == std::string::npos || sscanf(cl_.device_id.c_str() + bar + 1, "%d.%d", &a, &b) != 2) return 0;
    return a >= 20 && a < 100 && b >= 0 && b < 100 ? a * 100 + b : 0;
#endif
  }
  // The B60's own prompt tile (xe2_g21's 64 x 32, 8 column sub-groups, prefetch 1 ahead), on every compute runtime,
  // with the lean prompt loop (ARC_GEMM_XW_PFL=1, engine_xw.h xw_pfl_form) from 26.40 on Linux (xe2_g21_lean). On
  // 26.40.40196 the plain 64 x 32 loop was 10 % slower than the general 32 x 64 form, with no spill (two B60s:
  // MaineTim #19 1,732.5 against 1,922.0; skipzx-lab #57 1,731.8-1,738.1 against 1,916.4-1,923.1), and 64 x 32 with the
  // lean loop the fastest there: 1,984.5 / 1,984.6 (MaineTim) and 1,984.6-1,991.8 against 32 x 64 + lean 1,946.3-1,949.4
  // in four pairs (skipzx-lab), +2.2 % every pair, +3.5 % over the plain 32 x 64. Below 26.40 (26.05.37020) the lean
  // loop cost 64 x 32 6.6 %, so it stays off there. Each switch set by hand still wins; bit for bit either way (the
  // start check; both cards' logits 9333c5551ddebfb2)
  bool xe2_g21_tile() const { return xe2_g21(); }
  mutable int g21l_ = -1;
  bool xe2_g21_lean() const {
    if (g21l_ < 0) {
      const int v = neo_ver();
      g21l_ = xe2_g21() && v >= 2640 ? 1 : 0;
#ifndef _WIN32
      if (xe2_g21()) {  // (said in every case on Linux, the version read or not: issue #19's runs must show which rule ran)
        static std::once_flag said;
        const std::string drv = cl_.device_id.substr(cl_.device_id.rfind('|') + 1);
        std::call_once(said, [&] {
          if (!v)
            zlog::eprintf("inferzero: compute runtime version not read (driver string \"%s\"): the B60's die's 64 x 32 "
                          "prompt tile without the lean loop\n", drv.c_str());
          else
            zlog::eprintf("inferzero: compute runtime %d.%02d (%s): the B60's die's 64 x 32 prompt tile %s\n", v / 100,
                          v % 100, drv.c_str(),
                          v >= 2640 ? "with the lean loop (from 26.40, issues #19 / #57)" : "without the lean loop");
        });
      }
#endif
    }
    return g21l_ == 1;
  }
  // A discrete 16-lane card with at most 1,280 GPU threads (the B60's die and the Pro B65, 2026-11-21): the switches
  // that depend on how many threads fill the GPU, each measured there with the same logits or text:
  //  - the one-token GEMVs' rows by type, not by the thread count (ARC_GEMV_WAVE's single-token part, gemv_rows_by_threads):
  //    the 27B's generation +3.5 % and +2.4 % on two B60s (skipzx-lab #57, 23.29 -> 24.10 tok/s; MaineTim #19,
  //    23.36 -> 23.91) and +4.8 % on a B65 (teodortomas #47, release .21.02, 24.21 -> 25.36). Its 2-8-token part
  //    (MTP verification) stays, not measured apart;
  //  - 4 MTP drafts a step, not 3 (xe2_mtp_drafts): the D phase's coding question 41.63 -> 46.22 tok/s on the B65
  //    (+11 %), 49.69 -> 50.88 and 48.98 -> 49.24 on the B60s, every text the plain one's.
  // A Pro B70 (2,048 threads) keeps the thread-count rule (32.3 -> 35.2 tok/s there) and 3 drafts.
  mutable int t1280_ = -1;
  bool xe2_t1280() const {
    if (t1280_ < 0)
      t1280_ = !zrt::integrated() && cl_.xmx && !cl_.sg8 && !xehpc_on() && zrt::hw_threads() > 0 && zrt::hw_threads() <= 1280
                   ? 1 : 0;
    return t1280_ == 1;
  }
  static std::string xe2_cg_defs(int cg) { return cg != 1 ? " -DCG=" + std::to_string(cg) : std::string(); }
  // ARC_XALL (zero/engine_moe.h): a token's MoE layers skip reading their experts' ids and the cache's ensure() when
  // every expert is cached (XCache::all_in, checked at each token's first MoE layer). On by default on discrete cards
  // since 2026-11-09: a Pro B60 holding the 35B's 14.7 GiB of experts, package 2c132a9, 78.77 -> 88.05 tok/s, host
  // waits 43 -> 3 a token, the same tokens (issue #4). Off on iGPUs until 2026-12-03, because they never held a 35B's
  // experts then (2026-11-08: 83-87 % cached on the laptop, so no change). On every GPU since 2026-12-03: the laptop
  // (125H, 32 GB) now caches all of the 35B's and Inkling 2 Mini's experts. With ARC_XALL=1 they were bit for bit, host
  // waits 41 -> 1 and 49 -> 1 a token, and tg A B B A 21.39 / 21.50 -> 22.24 / 21.82 and 11.33 / 11.33 -> 11.52 /
  // 11.52 tok/s (docs/design-step-waits.md). A model not all cached (Flash Next) checks all_in once a token and goes on
  // as before. Since 2026-12-12 also the passes of 2-8 rows (verification, batched slots). ARC_XALL=0 / 1
  // ARC_GDN_L1PF (zero/engine_load.h, kernels/ops.cl gdn_recur): token t+D's DeltaNet operands prefetched into L1.
  // 2 by default on discrete cards since 2026-11-15: a Pro B70's 27B 4K prompt, gdn_recur 293 -> 263 ms, 2,216 ->
  // 2,247 tok/s, logits identical over 18,566 tokens (joshdev-de, issue #27; 2 / 4 the same, further ahead slower).
  // Where the driver lacks cl_intel_subgroup_buffer_prefetch the kernel ignores it. iGPUs: 0 (unchanged).
  // ARC_GDN_L1PF=0 (or 1: the kernel loads one token ahead anyway) turns it off, =D (2-64) sets the distance; with
  // ARC_GDN_PF >= 2 it does nothing (the register-prefetch loop has no L1 prefetch)
  // The default MTP drafts per step on discrete cards: 4 where the laptop's choice is 7 (the 27B). A Pro B70's 27B,
  // serverz --mtp, greedy, three 400-token answers (code / prose / json): 7 drafts 57.9 / 49.6 / 79.1 tok/s, 4 drafts
  // 64.9 / 53.4 / 79.1 (mean 62.2 -> 65.8, +6 %); each draft past 3 adds ~6-7 ms of verification a pass there, and the
  // later drafts are accepted less (joshdev-de, issue #27, a51686e). The iGPU keeps 7 (laptop: 3 -> 7 drafts 12.6 ->
  // 14.7 tok/s). --mtp-drafts N overrides either; DFlash2 keeps its 7.
  // 3 since 2026-11-18: the same B70, runz --mtp, a code prompt, 256 asked: drafts 2 / 3 / 4 58.2 / 59.8 / 57.5 tok/s,
  // accepted 75.0 / 70.6 / 60.4 %, 2.38 / 2.79 / 2.88 tokens a pass (joshdev-de, issue #27, 7368768): the 4th draft is
  // accepted too seldom to pay its verification
  // Alchemist (discrete, 8-lane XMX) 4 since 2026-11-21: an A770 (xe, 150 W), the 27B on a coding question, 256 tokens,
  // the full sweep's D phase: plain 22.02 tok/s; drafts 2 / 3 / 4 / 5 / 6 / 7 42.06 / 45.56 / 46.08 / 45.11 / 43.74 /
  // 40.75 (7 accepted 60.4 %, 4 76.8 %), every text the plain one's (skipzx-lab, issue #45). Its verify pass costs more
  // than a B-series card's (83.7 ms against a B60's 53.6), so its best count sits between theirs and the laptop's
  // A Data Center GPU Max (xehpc_on) 5 since 2026-11-23: hibagus's Max 1550 (#89 / #92), 5 drafts +7.5 % on the mean
  // against 4, the 5th draft costing 0-0.6 ms a pass there (its verify pass is cheap: wide XMX, HBM)
  int xe2_mtp_drafts(int d) const {
    if (d != 7 || zrt::integrated() || !cl_.xmx) return d;
    if (xehpc_on()) return 5;
    return cl_.sg8 || xe2_t1280() ? 4 : 3;  // (1,280 threads or fewer: 4, see xe2_t1280)
  }
  int xe2_gdn_l1pf() const {
    static const int e = getenv("ARC_GDN_L1PF") ? std::clamp(atoi(getenv("ARC_GDN_L1PF")), 0, 64) : -1;
    return e >= 0 ? e : (zrt::integrated() ? 0 : 2);
  }
  bool xe2_xall() const {
    static const int e = getenv("ARC_XALL") ? (atoi(getenv("ARC_XALL")) != 0 ? 1 : 0) : -1;
    return e < 0 ? true : e == 1;  // (every GPU since 2026-12-03; before it, discrete cards only)
  }
  // ARC_XSPLIT (layer_moe, the expert cache): a token whose layer has cached and missed experts runs the cached ones
  // while the others are read, then the others. Off by default on Alchemist since 2026-12-10: lact-lab's A770 (#165,
  // Windows, PCIe 4.0 x16, the golden prompt + 128, A B B A, the same logits bit for bit) Qwen4 35B precise
  // (ARC_XCACHE_GB=4, ARC_XRAM_GB=8, 87 % hits) 24.97 -> 28.21 tok/s (+13.0 %), Tiel-Coder 35B-A3B (67 % hits)
  // 17.20 -> 19.30 (+12.2 %) with it off. Kept where ARC_XCPU is on (its CPU experts run in the split path), so
  // ARC_XCPU=1 on an A770 still splits. B-series and iGPUs: on, until their own A B. ARC_XSPLIT=1 / 0 force it
  bool xe2_xsplit() const {
    static const int e = getenv("ARC_XSPLIT") ? (atoi(getenv("ARC_XSPLIT")) != 0 ? 1 : 0) : -1;
    if (e >= 0) return e == 1;
    return zrt::integrated() || !cl_.sg8 || xcpu_on();
  }

  // QUEUE 31.8: the XMX prompt GEMM's activations with 2D block loads (cl_intel_subgroup_2d_block_io, gemm.cl -DX2D): a
  // step's 8 token rows x 64 bytes in one 8b_8r32x2c load, the DPAS A operands as the hardware lays them out, instead of
  // 16 one-row block reads; the prefetch (-DX2D_PF) also asks for the next 64 bytes of those rows. Dense GEMMs only (the
  // MoE tile kernel reads rows through a row map). On by default wherever the driver offers them with XMX: a Pro B60's
  // 27B prompt went 608 -> 752 tok/s, 763 with the prefetch (issue #4, 2026-11-06). ARC_GEMM_2D=0 / ARC_GEMM_2D_PF=0 turn
  // them off. The start-time XMX check runs with them, and if they do not build or differ, XMX goes on without them
  bool x2d_ = false;
  static bool x2d_switch(const char* name) {
    const char* e = getenv(name);
    return e != nullptr ? atoi(e) != 0 : true;
  }
  std::string xe2_x2d() const {
    static const bool pf = x2d_switch("ARC_GEMM_2D_PF");
    return x2d_ ? std::string(pf ? " -DX2D -DX2D_PF" : " -DX2D") : std::string();
  }
  bool x2d_wanted() const { return xe2_ && cl_.block2d && x2d_switch("ARC_GEMM_2D"); }
  // ARC_GEMM_WPF=n (1..16): the XMX prompt GEMM prefetches its weights n 64-value chunks ahead (4: the next
  // superblock); off by default, a B60 to measure. Bit-identical
  std::string xe2_wpf() const {
    static const int n = getenv("ARC_GEMM_WPF") ? atoi(getenv("ARC_GEMM_WPF")) : 0;
    return xe2_ && !cl_.sg8 && n >= 1 && n <= 16 ? " -DWPF=" + std::to_string(n) : std::string();
  }

  // ---- attn_q8 on XMX (QUEUE F33.2, ARC_ATTN_XMX=1; zero/kernels/attn_x.cl in front of the ops parts): the prompt
  // attention's two integer dot products per 16-key tile as int8 DPAS, the rest attn_q8's; bit-identical. Discrete
  // Xe2 / Xe3 cards (16-lane DPAS), Qwen (one scale per row), up to 4 q heads per sub-group; ARC_ATTN_XEMU=1: DPAS
  // emulated on any GPU (tests). Checked once per device and shape at start against attn_q8 bit for bit on random data;
  // any difference keeps attn_q8 and says so. On by default on discrete cards since 2026-11-10: a Pro B60's prompts,
  // 64K tokens, 4B 2,017 -> 2,253, 9B 1,871 -> 2,028, 27B 605 -> 618, 35B 1,814 -> 2,000 tok/s, 4K +0.2-1 %, logits
  // bit-identical (issue #4, package bb8952f, bench\f33_sweep.ps1). On iGPUs with 16-lane XMX too since 2026-11-16:
  // an Arc B390 (Panther Lake, gee456, issue #31, release 2026.11.16.07, f33_sweep) at 65K tokens 4B 950 -> 1,079, 27B
  // 206 -> 215, 35B 795 -> 904 tok/s, 4K within 1 %, logits bit-identical. The 125H (no XMX) and the 140T (8 lanes)
  // never take it. ARC_ATTN_XMX=0 / 1
  std::string attnx_src_, attn_q8_defs_;
  static bool attn_xemu() {
    static const bool e = getenv("ARC_ATTN_XEMU") && atoi(getenv("ARC_ATTN_XEMU")) != 0;
    return e;
  }
  bool attnx_wanted() const {
    // (the attention plan's q8x since 2026-12-05, zero/gemm/attn_plan.h: ARC_ATTN_XMX, ARC_ATTN_PLAN=q8x / q8 / fx, or
    //  the kind's default (16-lane XMX))
    const gemm::AttnPlan& ap = attn_plan();
    // (an iGPU only where XMX passed its start-time checks, speed included (xmx_): one whose check kept DP4a runs the
    //  GPU's own defaults; audit 2026-11-17)
    const bool on = ap.q8x < 0 ? ap.q8x_kind && (!zrt::integrated() || xmx_) : ap.q8x == 1;
    return on && ((cl_.xmx && !cl_.sg8) || attn_xemu()) && !hp.gemma && !hp.swa_rings && attn_hs() <= 4 &&
           !attn_q8_defs_.empty();
  }
  std::string attnx_defs() const { return attn_q8_defs_ + " -DATTN_XMX" + (attn_xemu() ? " -DATTN_XMX_EMU" : ""); }
  void attnx_init() {
    attn_q8x_on_ = false;
    if (!attnx_wanted()) return;
    static std::mutex mu;
    static std::map<std::string, bool> known;
    const std::string key = cl_.device_id + "|" + attnx_defs();
    std::lock_guard<std::mutex> g(mu);
    auto it = known.find(key);
    if (it == known.end()) {
      const bool ok = attnx_check();
      it = known.emplace(key, ok).first;
      if (ok)
        zlog::eprintf("inferzero: prompt attention on XMX%s (bit-identical to attn_q8, checked)\n",
                attn_xemu() ? " (DPAS emulated: tests)" : "");
    }
    if (it->second) k_attn_q8_ = kernel("attnx", attnx_defs(), "attn_q8");
    attn_q8x_on_ = it->second;  // (the route's name in ARC_GEMM_PLAN's line: zero/gemm/strategies/attn.h)
  }
  bool attnx_check() {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    // one kv head, its q heads, 40 tokens at position 0 over a 48-slot cache: three tiles, the last one partial
    const int hpg = hp.n_head / hp.n_head_kv, hd = hp.qwen3 ? hp.head_dim : 256, nh = hpg, M = 40, cap = 48;
    const int nbc = cap / 16, blk_u = 4 * hd, tpw = attn_tpw(), lsz = attn_lsz();
    // (with ARC_KV_V4R both forms are built with -DV4R and read the first half of vq as 4-bit blocks: the same random
    //  bytes on both sides, inside the buffer; the same for attnfx_check)
    uint32_t seed = 4243;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    std::vector<uint32_t> qi((size_t)M * nh * hd / 4), kq((size_t)nbc * blk_u), vq((size_t)nbc * blk_u);
    for (auto& v : qi) v = rnd();
    for (auto& v : kq) v = rnd();
    for (auto& v : vq) v = rnd();
    std::vector<float> qsc((size_t)M * nh), ksc((size_t)nbc * 16), vsc((size_t)nbc * 16), out((size_t)M * nh * hd);
    // (scores of a few log2 units, so P takes mid-range bytes too: random int8 rows of 256 dims sum to ~1e5, so q scales
    //  of ~1e-5 with k scales of ~5e-2; 10x larger made P nearly 0 or 255 everywhere)
    for (auto& v : qsc) v = 1e-5f * (1 + rnd() % 100);
    for (auto& v : ksc) v = 1e-3f * (1 + rnd() % 100);
    for (auto& v : vsc) v = 1e-3f * (1 + rnd() % 100);
    std::vector<cl_mem> bufs;
    auto mk = [&](const void* p, size_t bytes) { cl_mem m = buf(bytes, p); bufs.push_back(m); return m; };
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    bool ok = true, built = true;
    try {
      const cl_mem bq = mk(qi.data(), qi.size() * 4), bqs = mk(qsc.data(), qsc.size() * 4), bk = mk(kq.data(), kq.size() * 4),
                   bks = mk(ksc.data(), ksc.size() * 4), bv = mk(vq.data(), vq.size() * 4), bvs = mk(vsc.data(), vsc.size() * 4);
      std::vector<int> id_pt;
      cl_mem bp = nullptr;
      if (kv_paged_on()) {
        id_pt.resize((size_t)nbc);
        for (int i = 0; i < nbc; ++i) id_pt[i] = i;
        bp = mk(id_pt.data(), id_pt.size() * 4);
      }
      std::vector<float> res[2];
      for (int x = 0; x < 2; ++x) {
        const cl_mem bo = mk(out.data(), out.size() * 4);
        cl_kernel k = x == 0 ? kernel("ops", attn_q8_defs_, "attn_q8") : kernel("attnx", attnx_defs(), "attn_q8");
        int cx = cap, nn = nh, p0 = 0, mm = M, win = 0, nlo = -1, nhi = -1;
        set_args(k, 0, bq, bqs, bk, bks, bv, bvs, cx, nn, p0, mm, bo, win, nlo, nhi);
        if (bp) set_last_arg(k, bp);
        size_t gws[2] = {(size_t)(M + tpw - 1) / tpw * lsz, 1}, lws[2] = {(size_t)lsz, 1};
        run("attnx_check", k, 2, gws, lws);
        res[x].resize(out.size());
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, bo, CL_TRUE, 0, res[x].size() * 4, res[x].data(), 0, nullptr, nullptr));
      }
      size_t diff = 0;
      for (size_t i = 0; i < out.size(); ++i) diff += memcmp(&res[0][i], &res[1][i], 4) != 0;
      if (diff) {
        zlog::eprintf("inferzero: prompt attention on XMX differs from attn_q8 in %zu of %zu values: attn_q8 "
                        "(please report)\n", diff, out.size());
        ok = false;
      }
    } catch (const zrt::GpuWaitError&) {
      for (cl_mem& m : bufs) free_buf(m);
      throw;
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: prompt attention on XMX does not build here (%s): attn_q8\n", e.what());
      built = false;
    }
    for (cl_mem& m : bufs) free_buf(m);
    return ok && built;
  }

  // ---- attn_fx (issue #27, 2026-11-15; zero/kernels/attn_fx.cl): the plain causal prompt attention as flash attention
  // on XMX for discrete Xe2 / Xe3 cards: 8 query tokens per sub-group (full 8-row int8 DPAS; attn_q8: 1 token x <= 4
  // heads), the same int8 K / V cache and output, P quantized per 32 keys instead of 16 (not bit-identical: checked at
  // start against attn_q8 on random data within a tolerance; KL in docs/before-after.md). A Pro B70's 27B: attention
  // 4K 118 -> 45 ms, 16K 1,709 -> 618 ms, 64K 26.96 -> 9.64 s (prompt 1,284 -> 1,944 tok/s). Windows, non-causal
  // spans and the sparse masks stay on attn_q8. On by default on discrete cards (16-lane XMX); ARC_ATTN_FX=0: attn_q8,
  // =1 forces it, =2 without the check (the kernel's timing ablations); ARC_ATTN_FX_WG="NT,NH": token groups of 8 x q
  // heads per work-group; ARC_ATTN_FX_PF=0: no L1 prefetch; ARC_ATTN_FX_DEFS: further -D options (tests)
  //
  // (attn_x8, the same flash attention on 8-lane XMX (ARC_ATTN_X8, _WG, _PSH, _LAZY; zero/kernels/attn_x8.cl), was
  //  removed on 2026-11-23: slower on both 8-lane GPUs, the A770 1.4-1.6x, PascalSoftwares' 140T 395 -> 382 tok/s at
  //  4K (#5). 8-lane GPUs keep attn_q8)
  std::string attnfx_src_, attnfx16_src_;
  cl_kernel k_attn_fx_ = nullptr;
  int fx_nt_ = 0, fx_nh_ = 0;
  bool attnfx_wanted() const {
    // (the attention plan's fx since 2026-12-05, zero/gemm/attn_plan.h: ARC_ATTN_FX, ARC_ATTN_PLAN=fx / q8 / q8x, or
    //  the kind's default (16-lane XMX))
    const gemm::AttnPlan& ap = attn_plan();
    // (on by default on discrete cards, and on iGPUs with 16-lane XMX since 2026-11-17: a B390's 27B 4K prompt attention
    //  377 -> 160 ms, issue #1; not on GPUs with 8-lane DPAS)
    // (an iGPU only where XMX passed its start-time checks, speed included (xmx_): one whose check kept DP4a runs the
    //  GPU's own defaults; audit 2026-11-17)
    const bool on = ap.fx < 0 ? ap.fx_kind && (!zrt::integrated() || xmx_) : ap.fx == 1;
    const int hd = hp.qwen3 ? hp.head_dim : 256;
    const bool model = !hp.gemma && !hp.swa_rings && hd % 32 == 0 && hd <= 256 && !attn_q8_defs_.empty();
    if (cl_.sg8) return false;
    return on && cl_.xmx && model;
  }
  std::string attnfx_defs() const {
    const int hd = hp.qwen3 ? hp.head_dim : 256, hpg = hp.n_head / hp.n_head_kv;
    // (the prefetch, its distance, the register file and the query's reads: the attention plan's since 2026-12-05,
    //  zero/gemm/attn_plan.h; the kind's entry or ARC_ATTN_PLAN's keys pf / pfd / grf / qre, or the switches below)
    const gemm::AttnPlan& ap = attn_plan();
    const bool pf = ap.fx_pf;  // (ARC_ATTN_FX_PF=0: no L1 prefetch)
    // (ARC_ATTN_FX_DEFS: further -D options for the kernel's variants, tests. Read each call: as a function-local
    //  static it came out empty, so the options never reached the build; found 2026-11-22)
    const char* xd = getenv("ARC_ATTN_FX_DEFS");
    const std::string extra = xd ? std::string(" ") + xd : std::string();
    // (2026-11-23, knobs for the Max 1550's sweep (attn_fx at a third of a B70's rate there, 86.8 % of its 262K prompt;
    //  hibagus, #89): ARC_ATTN_FX_PFD=N the L1 prefetch N spans ahead (1-4, default 1), ARC_ATTN_FX_GRF=128 the default
    //  register file (twice the threads an EU; the output alone holds 128 registers at 256 dims, so it may spill). The
    //  same results: the start-up check runs on each form, as for ARC_ATTN_FX_WG)
    const int pfd_n = ap.fx_pfd;
    // (the Max 1550's default since 2026-11-24, hibagus #48: attention at 32K 8,050 -> 6,232 ms, the 262K prompt 428 ->
    //  529 tok/s with the 128-register file alone, the deeper prefetch adding 0.3 %; every form passed the start
    //  check. ARC_ATTN_FX_GRF=256 the former form there, =128 on any GPU. The B-series keep 256 until they measure it.
    //  The kind's entry since 2026-12-05: zero/gemm/kind_defaults.h KindAttn fx_grf128)
    const bool grf128 = ap.fx_grf128;
    const std::string pfd = (pf ? " -DFX_PF" : "") + (pfd_n != 1 ? " -DFX_PFD=" + std::to_string(pfd_n) : std::string());
    // (ARC_ATTN_FX_QRE=0 / 1, 2026-12-04: the query read again each span, -DFX_QRE; the default per GPU kind, the
    //  kind's entry (fx_qre: its measurements in the note on attn_fx's re-read query above). Not added twice when
    //  ARC_ATTN_FX_DEFS already names it)
    const bool qre = ap.fx_qre && extra.find("FX_QRE") == std::string::npos;
    return std::string(grf128 ? "" : "-cl-intel-256-GRF-per-thread ") + "-DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
           " -DNT=" + std::to_string(fx_nt_) + " -DNH=" + std::to_string(fx_nh_) + pfd + (qre ? " -DFX_QRE" : "") + extra +
           v4r_opt() + kv_paged_opt();  // (ARC_KV_V4R / KV_PAGED)
  }
  const char* attnfx_which() const { return "attnfx"; }
  const char* attnfx_name() const { return "attn_fx"; }
  void attnfx_init() {
    if (!attnfx_wanted()) return;
    // (32 sub-groups, every thread slot of an Xe-core with 256 registers; two q heads where the GQA ratio is even: a
    //  B70's 27B 16K prompt, attention 965 ms at 4 x 6, 772 at 5 x 6, 707 at 16 x 2, 710 at 32 x 1. The attention
    //  plan's nt / nh since 2026-12-05 (zero/gemm/attn_plan.h: the kind's entry, ARC_ATTN_PLAN's nt= / nh=, or their
    //  alias ARC_ATTN_FX_WG="NT,NH"; at most 32 sub-groups, nh the largest divisor of the GQA ratio that fits))
    const int nt = attn_plan().fx_nt, nh = attn_plan().fx_nh;
    fx_nt_ = nt, fx_nh_ = nh;
    static std::mutex mu;
    static std::map<std::string, double> known;  // (-1: failed)
    const std::string key = cl_.device_id + "|" + attnfx_defs();
    std::lock_guard<std::mutex> g(mu);
    auto it = known.find(key);
    if (it == known.end()) {
      // (ARC_ATTN_FX=2: no check, for the kernel's timing ablations, whose results are wrong on purpose)
      const bool nocheck = getenv("ARC_ATTN_FX") && atoi(getenv("ARC_ATTN_FX")) == 2;
      const double d = nocheck ? 0.0 : attnfx_check();
      it = known.emplace(key, d).first;
      if (d >= 0)
        zlog::eprintf("inferzero: prompt attention as flash attention on XMX (%s, %d x 8 tokens x %d heads a work-group; "
                      "against attn_q8: max difference %.1e of the output range)\n", attnfx_name(), nt, nh, d);
    }
    if (it->second >= 0) k_attn_fx_ = kernel(attnfx_which(), attnfx_defs(), attnfx_name());
  }
  // gws / lws of attn_fx for T tokens and nkv KV heads
  void attnfx_grid(int T, int nkv, size_t gws[2], size_t lws[2]) const {
    const int hpg = hp.n_head / hp.n_head_kv, tq = 8 * fx_nt_, lsz = 16 * fx_nt_ * fx_nh_;
    gws[0] = (size_t)(T + tq - 1) / tq * lsz, gws[1] = (size_t)nkv * (hpg / fx_nh_);
    lws[0] = (size_t)lsz, lws[1] = 1;
  }
  // attn_fx against the current attn_q8 (attn_x or the DP4a form: bit-identical to each other) on random data: one KV
  // head and its q heads, two cases (40 tokens at 0 over a 48-slot cache; 45 tokens at 27 over 80 slots: a partial span,
  // the causal edge inside a span, earlier keys). Returns the largest difference over the largest output value, or -1
  double attnfx_check() {
    const int hpg = hp.n_head / hp.n_head_kv, hd = hp.qwen3 ? hp.head_dim : 256, nh = hpg, tpw = attn_tpw(), lsz = attn_lsz();
    const double tol = 2e-2;
    uint32_t seed = 4247;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    std::vector<cl_mem> bufs;
    auto mk = [&](const void* p, size_t bytes) { cl_mem m = buf(bytes, p); bufs.push_back(m); return m; };
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    double worst = 0;
    try {
      const struct { int M, p0, cap; } cases[2] = {{40, 0, 48}, {45, 27, 80}};
      for (int ci = 0; ci < 2; ++ci) {
        const auto& c = cases[ci];
        const int nbc = c.cap / 16, blk_u = 4 * hd;
        std::vector<uint32_t> qi((size_t)c.M * nh * hd / 4), kq((size_t)nbc * blk_u), vq((size_t)nbc * blk_u);
        for (auto& v : qi) v = rnd();
        for (auto& v : kq) v = rnd();
        for (auto& v : vq) v = rnd();
        std::vector<float> qsc((size_t)c.M * nh), ksc((size_t)nbc * 16), vsc((size_t)nbc * 16), out((size_t)c.M * nh * hd);
        for (auto& v : qsc) v = 1e-5f * (1 + rnd() % 100);
        for (auto& v : ksc) v = 1e-3f * (1 + rnd() % 100);
        for (auto& v : vsc) v = 1e-3f * (1 + rnd() % 100);
        const cl_mem bq = mk(qi.data(), qi.size() * 4), bqs = mk(qsc.data(), qsc.size() * 4), bk = mk(kq.data(), kq.size() * 4),
                     bks = mk(ksc.data(), ksc.size() * 4), bv = mk(vq.data(), vq.size() * 4), bvs = mk(vsc.data(), vsc.size() * 4);
        cl_mem bp = nullptr;
        if (kv_paged_on()) {
          std::vector<int> id_pt((size_t)nbc);
          for (int i = 0; i < nbc; ++i) id_pt[i] = i;
          bp = mk(id_pt.data(), id_pt.size() * 4);
        }
        std::vector<float> res[2];
        for (int x = 0; x < 2; ++x) {
          const cl_mem bo = mk(out.data(), out.size() * 4);
          cl_kernel k = x == 0 ? k_attn_q8_ : kernel(attnfx_which(), attnfx_defs(), attnfx_name());
          int cx = c.cap, nn = nh, p0 = c.p0, mm = c.M, win = 0, nlo = -1, nhi = -1;
          set_args(k, 0, bq, bqs, bk, bks, bv, bvs, cx, nn, p0, mm, bo, win, nlo, nhi);
          if (bp) set_last_arg(k, bp);
          size_t gws[2] = {(size_t)(c.M + tpw - 1) / tpw * lsz, 1}, lws[2] = {(size_t)lsz, 1};
          if (x == 1) attnfx_grid(c.M, 1, gws, lws);
          run("attnfx_check", k, 2, gws, lws);
          res[x].resize(out.size());
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, bo, CL_TRUE, 0, res[x].size() * 4, res[x].data(), 0, nullptr, nullptr));
        }
        double mref = 0, mdiff = 0;
        for (size_t i = 0; i < out.size(); ++i) {
          mref = std::max(mref, (double)std::fabs(res[0][i]));
          const double d = std::fabs((double)res[0][i] - res[1][i]);
          mdiff = std::isfinite(d) ? std::max(mdiff, d) : 1e30;
        }
        worst = std::max(worst, mref > 0 ? mdiff / mref : 1e30);
      }
      if (worst > tol) {
        zlog::eprintf("inferzero: %s differs from attn_q8 by %.2e of the output range (more than %.0e): attn_q8 "
                      "(please report)\n", attnfx_name(), worst, tol);
        worst = -1;
      }
    } catch (const zrt::GpuWaitError&) {
      for (cl_mem& m : bufs) free_buf(m);
      throw;
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: %s does not build here (%s): attn_q8\n", attnfx_name(), e.what());
      worst = -1;
    }
    for (cl_mem& m : bufs) free_buf(m);
    return worst;
  }

  // ---- the chunked DeltaNet on XMX (QUEUE F33.1, ARC_GDN_CHUNK=3; zero/kernels/gdn_x.cl): gdn_chunk_x where DPAS
  // takes 16-lane sub-groups (discrete Xe2 / Xe3), gdn_chunk_x8 where it takes 8 (the Arc 140T); without XMX
  // (or when the check fails) layer_gdn runs gdn_recur. ARC_GDN_XEMU=1 / 8 / 16: DPAS emulated on any GPU, in its own / the 8- / 16-lane form
  // (tests). Checked once per device and form at start against gdn_chunk on random data (2 heads, 100 tokens: three
  // chunks and a short one; gated and fused gates); outputs or states more than 1e-4 of their size apart: not used.
  std::string gdnx_src_;
  bool gdnx_ = false;
  bool gdnx_wanted() const { return gdn_chunk_mode() == 3 && (cl_.xmx || gdn_xemu()); }
  bool gdnx_8() const { return gdn_xemu() == 8 || (gdn_xemu() != 16 && cl_.sg8); }
  const char* gdnx_name() const { return gdnx_8() ? "gdn_chunk_x8" : "gdn_chunk_x"; }
  size_t gdnx_wg() const { return gdnx_8() ? 128 : 256; }
  std::string gdnx_defs(bool fuse) const {
    return std::string("-cl-intel-256-GRF-per-thread -DGDN_XMX") + (gdnx_8() ? " -DGDN_XMX8" : "") +
           (gdn_xemu() ? " -DGDN_XMX_EMU" : "") + (fuse ? " -DFUSE_GATES" : "");
  }
  void gdnx_init() {
    if (!gdnx_wanted()) return;
    static std::mutex mu;
    static std::map<std::string, bool> known;
    const std::string key = cl_.device_id + "|" + gdnx_name() + (gdn_xemu() ? "|emulated" : "");
    std::lock_guard<std::mutex> g(mu);
    auto it = known.find(key);
    if (it == known.end()) {
      const bool ok = gdnx_check();
      it = known.emplace(key, ok).first;
      if (ok)
        zlog::eprintf("inferzero: chunked DeltaNet on XMX, %d lanes%s (results checked against gdn_chunk)\n",
                gdnx_8() ? 8 : 16, gdn_xemu() ? " (DPAS emulated: tests)" : "");
    }
    gdnx_ = it->second;
  }
  bool gdnx_check() {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    const int nk = 1, nv = 2, M = 100, C = 2 * nk * 128 + nv * 128;
    uint32_t seed = 977;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float)(seed >> 8) / 16777216.0f; };  // [0, 1)
    auto nrm = [&]() { return (rnd() + rnd() + rnd() - 1.5f) * 2.0f; };
    std::vector<float> xh((size_t)M * C), raw((size_t)M * 2 * nv), gated((size_t)M * 2 * nv), dtb(nv), ssa(nv),
        s0((size_t)nv * 128 * 128);
    for (int t = 0; t < M; ++t) {
      float* r = &xh[(size_t)t * C];
      for (int c = 0; c < C; ++c) r[c] = nrm();
      for (int hd = 0; hd < 2 * nk; ++hd) {  // (q then k rows of unit length, q times 1/sqrt(128), as gdn_conv makes them)
        float ss = 0.0f;
        for (int i = 0; i < 128; ++i) ss += r[hd * 128 + i] * r[hd * 128 + i];
        const float sc = (hd < nk ? 1.0f / std::sqrt(128.0f) : 1.0f) / std::sqrt(ss);
        for (int i = 0; i < 128; ++i) r[hd * 128 + i] *= sc;
      }
      for (int i = 0; i < 2 * nv; ++i) raw[(size_t)t * 2 * nv + i] = nrm() * 2.0f;
    }
    for (int hh = 0; hh < nv; ++hh) { dtb[hh] = nrm(); ssa[hh] = -std::exp(nrm()); }
    for (auto& v : s0) v = nrm() * 0.1f;
    for (int t = 0; t < M; ++t)
      for (int hh = 0; hh < nv; ++hh) {  // (gdn_gates' form)
        const float a = raw[(size_t)t * 2 * nv + hh] + dtb[hh];
        gated[(size_t)t * 2 * nv + hh] = std::exp((a > 20.0f ? a : std::log(1.0f + std::exp(a))) * ssa[hh]);
        gated[(size_t)t * 2 * nv + nv + hh] = 1.0f / (1.0f + std::exp(-raw[(size_t)t * 2 * nv + nv + hh]));
      }
    std::vector<cl_mem> bufs;
    auto mk = [&](const std::vector<float>& v) { cl_mem m = buf(v.size() * 4, v.data()); bufs.push_back(m); return m; };
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    bool ok = true;
    double worst = 0.0;
    try {
      const cl_mem bx = mk(xh), bdt = mk(dtb), bsa = mk(ssa);
      for (int fuse = 0; fuse < 2 && ok; ++fuse) {
        const cl_mem bab = mk(fuse ? raw : gated);
        std::vector<float> out[2], st[2];
        for (int x = 0; x < 2; ++x) {
          const cl_mem bS = mk(s0), bo = mk(std::vector<float>((size_t)M * nv * 128, 0.0f));
          cl_kernel k = x == 0 ? kernel("ops", std::string("-cl-intel-256-GRF-per-thread") + (fuse ? " -DFUSE_GATES" : ""), "gdn_chunk")
                               : kernel("gdnx", gdnx_defs(fuse != 0), gdnx_name());
          int Ci = C, nki = nk, nvi = nv, Mi = M;
          set_args(k, 0, bx, Ci, bab, nki, nvi, bS, Mi, bo, bS);
          if (fuse) set_args(k, 9, bdt, bsa);
          size_t g1 = x == 0 ? (size_t)nv * 2 * 256 : (size_t)nv * gdnx_wg(), l1 = x == 0 ? 256 : gdnx_wg();
          run("gdnx_check", k, 1, &g1, &l1);
          out[x].resize((size_t)M * nv * 128);
          st[x].resize(s0.size());
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, bo, CL_TRUE, 0, out[x].size() * 4, out[x].data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, bS, CL_TRUE, 0, st[x].size() * 4, st[x].data(), 0, nullptr, nullptr));
        }
        for (const auto* pr : {&out, &st}) {
          double e = 0.0, m = 0.0;
          bool fin = true;
          for (size_t i = 0; i < (*pr)[0].size(); ++i) {
            fin = fin && std::isfinite((*pr)[1][i]);
            e = std::max(e, (double)std::fabs((*pr)[1][i] - (*pr)[0][i]));
            m = std::max(m, (double)std::fabs((*pr)[0][i]));
          }
          const double rel = m > 0.0 ? e / m : 1.0;
          worst = std::max(worst, rel);
          if (!fin || !(rel < 1e-4)) ok = false;
        }
      }
    } catch (const zrt::GpuWaitError&) {
      for (cl_mem& m : bufs) free_buf(m);
      throw;  // (a GPU that hangs: not a verdict on the kernel)
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: the chunked DeltaNet on XMX does not build here (%s): gdn_chunk instead\n", e.what());
      ok = false;
      worst = -1.0;
    }
    for (cl_mem& m : bufs) free_buf(m);
    if (!ok && worst >= 0.0)
      zlog::eprintf("inferzero: the chunked DeltaNet on XMX differs from gdn_chunk (%.2e of the result): gdn_chunk "
                      "instead (please report)\n", worst);
    else if (ok && gdn_xemu())
      zlog::eprintf("inferzero: chunked DeltaNet XMX check: largest difference %.2e of the result\n", worst);
    return ok;
  }

  // ---- the f16 XMX prompt GEMM (kernels/gemm_x16.cl) for the W8 layouts (the 27B's IQ3_S, decoded just in time).
  // Off until measured on a B60: ARC_X16=1 on a discrete GPU with XMX. ARC_X16_TRY=1 anywhere, DPAS emulated where
  // the GPU has none (tests of the kernel's layouts on this laptop). Taken only once its results match the DP4a
  // kernel's on random data within f16 rounding (not bit for bit: f16 weights, f32 sums in another order).
  // ARC_X16_TM=8 / 16 / 32: tokens per sub-group (default 32); ARC_X16_GRF=128: the default register file (256 else)
  bool x16_ = false, x16_emu_ = false;
  std::string x16_src_;
  cl_mem x16_ah_ = nullptr, x16_rs_ = nullptr;  // (the f16 activations and each row's scale: x16_reserve)
  size_t x16_ah_bytes_ = 0, x16_rs_bytes_ = 0;
  static int x16_tm() {
    static const int tm = [] {
      const int t = getenv("ARC_X16_TM") ? atoi(getenv("ARC_X16_TM")) : 32;
      if (t == 8 || t == 16 || t == 32) return t;
      zlog::eprintf("inferzero: ARC_X16_TM=%d not supported (8, 16 or 32): 32\n", t);
      return 32;
    }();
    return tm;
  }
  // tokens per sub-group for a chunk of Mp rows: x16_tm(), or fewer where Mp is not a multiple of it (short chunks
  // are padded to 16 rows only); 0: none fits (gemm.cl then)
  static int x16_tm_for(int Mp) {
    for (int t = x16_tm(); t >= 8; t /= 2)
      if (Mp % t == 0) return t;
    return 0;
  }
  // ARC_X16_CG=2 / 4: 16-column groups per sub-group (default 1). Each 8-token read of the activations then feeds 2 or
  // 4 DPAS instead of 1 (sycl-tla's BMG GEMM: 32 x 64 per sub-group); a matrix whose groups it does not divide keeps 1
  static int x16_cg_for(int N) {
    static const int cg = [] {
      const int c = getenv("ARC_X16_CG") ? atoi(getenv("ARC_X16_CG")) : 1;
      if (c == 1 || c == 2 || c == 4) return c;
      zlog::eprintf("inferzero: ARC_X16_CG=%d not supported (1, 2 or 4): 1\n", c);
      return 1;
    }();
    return (N / 16) % cg == 0 ? cg : 1;
  }
  cl_kernel x16_kernel(int qtype, int cg, int tm) {
    static const bool g128 = getenv("ARC_X16_GRF") && std::string(getenv("ARC_X16_GRF")) == "128";
    return kernel("x16", std::string(g128 ? "" : "-cl-intel-256-GRF-per-thread ") + "-DQTYPE=" + std::to_string(qtype) +
                             " -DX16_TM=" + std::to_string(tm) + (cg != 1 ? " -DX16_CG=" + std::to_string(cg) : "") +
                             (x16_emu_ ? " -DX16_EMU" : "") + (cl_.sg8 ? " -DX16_SG8" : ""),
                  "gemm_x16");
  }
  bool x16_wanted() const {
    const bool tr = getenv("ARC_X16_TRY") && atoi(getenv("ARC_X16_TRY")) != 0;
    // (iGPUs: only those with 8-lane DPAS, the 140T, where the int8 XMX GEMM lost to DP4a in its rescaling: gemm_x16.cl
    //  -DX16_SG8, 2026-11-08; the 16-lane iGPUs have not been measured with it)
    return tr || (getenv("ARC_X16") && atoi(getenv("ARC_X16")) != 0 && cl_.xmx && (!zrt::integrated() || cl_.sg8));
  }
  void x16_init() {
    if (!x16_wanted()) return;
    x16_emu_ = !cl_.xmx;
    // (once per device and kind of DPAS: a split model's GPUs are all one device (ClRt::open_devices) and need not
    //  check again; an engine on another device in the same process checks for itself)
    static std::mutex mu;
    static std::map<std::string, bool> known;
    const std::string key = cl_.device_id + (x16_emu_ ? "|emulated" : "");
    std::lock_guard<std::mutex> g(mu);
    auto it = known.find(key);
    if (it == known.end()) {
      const bool ok = x16_check();
      it = known.emplace(key, ok).first;
      if (ok)
        zlog::eprintf("inferzero: f16 XMX on for the W8 prompt GEMMs%s (results checked against DP4a)\n",
                x16_emu_ ? " (DPAS emulated: tests)" : "");
    }
    x16_ = it->second;
  }
  // its buffers at their full size with the others (alloc_buffers), so the memory plan counts them (27B, 4096-token
  // chunks: 143 MB) and a prompt never allocates mid-pass; a dry run (--ctx auto's estimate) counts them too
  void x16_reserve(size_t M, int maxK) {
    if (!x16_ && !(opt.dry && x16_wanted())) return;
    free_buf(x16_ah_);
    free_buf(x16_rs_);
    x16_ah_bytes_ = M * (size_t)maxK * 2;
    x16_rs_bytes_ = M * 4;
    x16_ah_ = buf(x16_ah_bytes_);
    x16_rs_ = buf(x16_rs_bytes_);
  }
  // aq / asc (act32: scales per 32 values, else per 256) of Mp rows to f16 in x16_ah_, the rows' scales in x16_rs_
  void x16_act(cl_mem aq, cl_mem asc, int Mp, int K, int act32) {
    const size_t ab = (size_t)Mp * K * 2, rb = (size_t)Mp * 4;
    if (x16_ah_bytes_ < ab) {  // (only the start-up check: the engine's are reserved whole)
      free_buf(x16_ah_);
      x16_ah_ = buf(ab);
      x16_ah_bytes_ = ab;
    }
    if (x16_rs_bytes_ < rb) {
      free_buf(x16_rs_);
      x16_rs_ = buf(rb);
      x16_rs_bytes_ = rb;
    }
    cl_kernel k = kernel("x16", "-DACT_ONLY", "act_half");
    set_args(k, 0, aq, asc, Mp, K, act32, x16_ah_, x16_rs_);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    // (--prof's bytes: the int8 rows and their scales read, the f16 rows and their scales written)
    launch_bytes((uint64_t)Mp * K + (uint64_t)Mp * (K / (act32 ? 32 : 256)) * 4 + (uint64_t)Mp * K * 2 + (uint64_t)Mp * 4);
    run("x16_act", k, 2, gws, lws);
  }
  // one GEMM, as matmul1 launches gemm.cl (row groups, split-K over ~17 superblocks of long rows); false: not a
  // shape or layout it takes (the caller runs gemm.cl)
  bool x16_launch(const char* name, int qtype, cl_mem wq, cl_mem wh, cl_mem aq, cl_mem asc, int Mp, int N, int K,
                  cl_mem C, int ldc, int c_off, int a, int act32) {
    const int tm = x16_tm_for(Mp);
    if (qtype < 100 || qtype > 103 || !tm || N % 16 || K % 256) return false;
    x16_act(aq, asc, Mp, K, act32);
    const int cg = cl_.sg8 ? 1 : x16_cg_for(N);
    cl_kernel k = x16_kernel(qtype, cg, tm);
    static const int rg_env = getenv("ARC_GEMM_RG") ? std::max(1, atoi(getenv("ARC_GEMM_RG"))) : 4;
    static const int wgy_max = getenv("ARC_GEMM_WGY") ? atoi(getenv("ARC_GEMM_WGY")) : 8;
    static const int sk_sb = getenv("ARC_GEMM_SPLIT") ? std::clamp(atoi(getenv("ARC_GEMM_SPLIT")), 0, 4096) : 17;  // (clamped: no overflow of the piece count)
    // (the fused SwiGLU needs the whole sum in one piece: silu(gate) * (u1 + u2), not silu(gate) * u1 + u2)
    const int nsb = K / 256, splits = a != 2 && K > 8192 && sk_sb > 0 ? (nsb + sk_sb - 1) / sk_sb : 1, rgroup = rg_env;
    int wgy = 1;
    while (wgy < wgy_max && (Mp / tm) % (wgy * 2) == 0) wgy *= 2;
    size_t gws[2] = {(size_t)N / cg * (Mp / tm / wgy), (size_t)wgy}, lws[2] = {16, (size_t)wgy};
    for (int sp = 0; sp < splits; ++sp) {
      int s0 = nsb * sp / splits, s1 = nsb * (sp + 1) / splits, ac = sp == 0 ? a : 1, M = Mp;
      set_args(k, 0, wq, wh, x16_ah_, x16_rs_, C, M, N, K, ldc, c_off, ac, rgroup, s0, s1);
      {  // (--prof's bytes: the int8 weight and its scales, the f16 activations and their rows' scales, the output.
         //  Its products are f16 on XMX, not int8: no operations counted against the int8 peak)
        const uint64_t kp = (uint64_t)(s1 - s0) * 256;
        launch_bytes((uint64_t)N * kp + (uint64_t)N * (kp / 256) * w8_hdr_bytes(qtype) + (uint64_t)Mp * (kp * 2 + 4) +
                     (uint64_t)Mp * N * 4 * (ac ? 2 : 1));
      }
      run(name, k, 2, gws, lws);
    }
    return true;
  }
  bool x16_matmul(const char* name, const GpuWeight& w, cl_mem wq, cl_mem wh, int Mp, cl_mem C, int ldc, int c_off,
                  int a, bool act32) {
    return x16_launch(name, w.gemm_qtype, wq, wh, aq_, asc_, Mp, w.N, w.K, C, ldc, c_off, a, act32 ? 1 : 0);
  }
  // random W8 weights and int8 activations (with their true per-16 sums, which the DP4a kernel's min term reads),
  // activation scales spread over three decades (each row's largest divides the rest): every W8 layout, per-32 and
  // per-256 activation scales; stored / added / fused SwiGLU through x16_launch (the engine's grid: a partial row
  // group, a column offset and a row stride wider than N; 96 x 64 at x16_tm(), 80 x 48 at 16 tokens with one column
  // group) and split-K pieces; against gemm.cl without XMX. A case passes when its error is below 0.5 % of the
  // result's size (f16 rounding ~0.03 %; a wrong layout ~100 %)
  bool x16_check() {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    const int K = 2048, nsb = K / 256;
    uint32_t seed = 4242;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    auto rndf = [&](float lo, float span) { return lo + (float)(rnd() % 10000) * (span / 10000.0f); };
    std::string bad;
    double worst = 0;
    std::vector<cl_mem> bufs;
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    bool built = true;
    try {
      for (auto [M, N] : {std::pair{96, 64}, std::pair{80, 48}}) {
        const int ng = N / 16, ldc = N + 32, coff = 16;
        std::vector<uint32_t> wq((size_t)ng * nsb * 4 * 16 * 16), wh((size_t)ng * nsb * 10 * 16);
        for (auto& v : wq) v = rnd();
        for (auto& v : wh) {
          const float f = rndf(0.001f, 0.01f);
          memcpy(&v, &f, 4);
        }
        std::vector<int8_t> aq((size_t)M * K);
        for (auto& v : aq) v = (int8_t)(rnd() >> 24);
        std::vector<float> asc((size_t)(K / 32) * M), c0((size_t)M * ldc);
        for (auto& v : asc) v = 0.02f * std::pow(10.0f, -rndf(0.0f, 3.0f));
        for (auto& v : c0) v = rndf(-2.0f, 4.0f);
        std::vector<uint16_t> ab((size_t)(K / 16) * M);
        for (int m = 0; m < M; ++m)
          for (int b = 0; b < K / 16; ++b) {
            int sum = 0;
            for (int i = 0; i < 16; ++i) sum += aq[(size_t)m * K + b * 16 + i];
            ab[(size_t)b * M + m] = (uint16_t)(int16_t)sum;
          }
        cl_mem bq = buf(wq.size() * 4, wq.data()), bh = buf(wh.size() * 4, wh.data()), ba = buf(aq.size(), aq.data()),
               bs = buf(asc.size() * 4, asc.data()), bb = buf(ab.size() * 2, ab.data()), bc = buf(c0.size() * 4);
        bufs.insert(bufs.end(), {bq, bh, ba, bs, bb, bc});
        for (int q : {101, 100, 103, 102})
          for (int a32 = 1; a32 >= 0; --a32)
            for (int mode = 0; mode < 4; ++mode) {  // store, split-K pieces, add, fused SwiGLU
              std::vector<float> out[2];
              const int acc = mode == 2 ? 1 : mode == 3 ? 2 : 0, pieces = mode == 1 ? 3 : 1;
              for (int x = 0; x < 2; ++x) {
                CL_CHECK(clEnqueueWriteBuffer(cl_.queue, bc, CL_TRUE, 0, c0.size() * 4, c0.data(), 0, nullptr, nullptr));
                if (x == 1 && pieces == 1) {
                  if (!x16_launch("x16_check", q, bq, bh, ba, bs, M, N, K, bc, ldc, coff, acc, a32)) throw std::runtime_error("shape not taken");
                } else {
                  for (int sp = 0; sp < pieces; ++sp) {
                    int s0 = nsb * sp / pieces, s1 = nsb * (sp + 1) / pieces, ac = sp == 0 ? acc : 1;
                    int MM = M, NN = N, KK = K, ld = ldc, co = coff, rg = 2;
                    if (x == 0) {
                      cl_kernel k = gemm_kernel(q, a32 != 0, 0, 1);
                      size_t gws[2] = {(size_t)N * (M / gemm_tm()), 1}, lws[2] = {16, 1};
                      set_args(k, 0, bq, bh, ba, bs, bb, bc, MM, NN, KK, ld, co, ac, rg, s0, s1);
                      run("x16_check", k, 2, gws, lws);
                    } else {
                      x16_act(ba, bs, M, K, a32);
                      const int cg = cl_.sg8 ? 1 : x16_cg_for(N), tm = x16_tm_for(M);
                      cl_kernel k = x16_kernel(q, cg, tm);
                      size_t gws[2] = {(size_t)N / cg * (M / tm), 1}, lws[2] = {16, 1};
                      set_args(k, 0, bq, bh, x16_ah_, x16_rs_, bc, MM, NN, KK, ld, co, ac, rg, s0, s1);
                      run("x16_check", k, 2, gws, lws);
                    }
                  }
                }
                out[x].resize(c0.size());
                CL_CHECK(clEnqueueReadBuffer(cl_.queue, bc, CL_TRUE, 0, out[x].size() * 4, out[x].data(), 0, nullptr, nullptr));
              }
              double e2 = 0, r2 = 0;
              bool fin = true;
              for (size_t i = 0; i < c0.size(); ++i) {  // (the columns outside [coff, coff + N) must stay as they were)
                fin = fin && std::isfinite(out[0][i]) && std::isfinite(out[1][i]);
                e2 += (double)(out[1][i] - out[0][i]) * (out[1][i] - out[0][i]);
                r2 += (double)(out[0][i] - (mode == 2 ? c0[i] : 0.0f)) * (out[0][i] - (mode == 2 ? c0[i] : 0.0f));
              }
              const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 1.0;
              worst = std::max(worst, rel);
              if (!fin || !(rel < 5e-3))
                bad += " " + std::to_string(M) + "x" + std::to_string(N) + "/" + std::to_string(q) + (a32 ? "/act32" : "") +
                       "/" + std::to_string(mode) + " (" + std::to_string(rel) + ")";
            }
      }
    } catch (const zrt::GpuWaitError&) {
      for (cl_mem& m : bufs) free_buf(m);
      throw;  // (a split model's GPU that hangs: not a verdict on the kernels, which is kept per device)
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: the f16 XMX kernels do not build here (%s): not used\n", e.what());
      built = false;
    }
    for (cl_mem& m : bufs) free_buf(m);
    if (!built) return false;
    if (!bad.empty()) zlog::eprintf("inferzero: f16 XMX results differ from DP4a (%s ): not used (please report)\n", bad.c_str());
    else if (getenv("ARC_X16_TRY")) zlog::eprintf("inferzero: f16 XMX check: largest error %.2e of the result\n", worst);
    return bad.empty();
  }

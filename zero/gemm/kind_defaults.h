// The shared GEMM layer's per-kind entries (Phase 2's second part, docs/design-qwen4.md section 2 item 1): what each
// GPU kind's dense GEMM and GEMV parameters are when no switch is set, and since item 3 its MoE experts' (the expert
// strategy, zero/gemm/strategies/expert.h). Before, each default was an expression of the
// GPU's traits in zero/xe2/engine_xe2.h (integrated or not, 8-lane sub-groups or not, a Max, the thread count); now the
// kind (zero/gemm/kind.h) names its entry, and the facts that still vary inside one kind are inputs:
//  - dpas: the driver offers DPAS (ClRt::xmx). The kind is the hardware; whether XMX is usable is a filter, not a kind;
//  - threads: the GPU's thread count (a Pro B60 / B65 1,280, a B70 2,048, both Xe2HPG);
//  - moe: a mixture-of-experts model (the one-token GEMV's reads ahead were measured apart for it).
// A switch set by hand still wins, as before (the engine's helpers read it first). A plain header without the runtime,
// so tests/test_gemm_params.cpp checks every kind against the expressions it replaces on any PC.
// The entries give today's values for the real hardware of each kind. Two cases where the traits and the kind differ
// change with it: ARC_NO_SG8=1 (a test switch: the 16-lane kernels on an 8-lane GPU) no longer gives an Alchemist card
// the B-series' GEMV rules and register file, and DG1 (Xe-LP, discrete, no DPAS) had none of them anyway.
#pragma once
#include "kind.h"

namespace gemm {

// A kind's attention defaults (the attention strategy, zero/gemm/attn_plan.h; moved from zero/xe2/engine_xe2.h,
// engine_setup.h and engine.h attn_decode_rows, 2026-12-05, today's values):
//  - fx, q8x: attn_fx and attn_q8 on XMX by default, on the kinds with 16-lane XMX (Lunar Lake, Panther Lake, the
//    B-series, a Max; an iGPU only where XMX passed its start-up checks). Before, the default was "a discrete card, or
//    an iGPU with 16-lane XMX"; the 8-lane kinds never took either (ARC_NO_SG8=1, a test switch, no longer gives an
//    Alchemist card these defaults: ARC_ATTN_PLAN=fx / q8x still does);
//  - fa_gq / fa_gq_nodpas: attn_fa's q heads a sub-group at most, with and without DPAS offered: 2 on Xe-LPG without
//    DPAS (Meteor Lake, Arrow Lake: at 4 the driver spilled Flash Next's precise forms 3.3-3.5 KB, 2026-12-02), else 4;
//    since 2026-12-08 2 on every kind with 32-byte registers, DPAS or not (the 140T, Alchemist) and 1 on Xe-LP (DG1):
//    ocloc 26.40 at 256 registers, plain / FA_QSA / FA_QSA_SPLIT, arl-h GQ 4 131 / 132 / 166 scratch messages, dg2-g10
//    125 / 128 / 161, GQ 2 0; dg1 GQ 2 71 / 78 / 124, GQ 1 0 (tof06's 140T, #127: 2,592 / 2,432 bytes at GQ 4)
//    fa_gq_linux: on Linux, where set (> 0), in place of fa_gq: 8 on the B-series (2026-12-07; Qwen4's precise mode at
//    32K, the logits unchanged: B580 +3.4 % twice, attention -22 %; B60s +6.7 / +7.4 %; B70 attention -14 / -17 %).
//    Windows keeps 4: a Windows B580 measured attention +34 % at gq 8 (docs/xe2-tuning.md)
//  - fx_sgs / fx_nh: attn_fx's sub-groups a work-group at most and its q heads a sub-group where they divide the GQA
//    ratio (32 x 2 heads: a B70's 27B 16K prompt, attention 707 ms against 965 at 4 x 6); fx_grf128: its default
//    register file (a Max since 2026-11-24, hibagus #48: the 262K prompt 428 -> 529 tok/s); fx_pfd: the L1 prefetch's
//    distance in spans; fx_qre: the query read again each span (off everywhere until a Windows B60 / B70 A B B A);
//  - ps_*: attn_ps's dim groups, q heads and tokens a sub-group, tokens a work-group, its start; pns 0: never;
//  - dec_sg / dec_smax: up to 8 rows' key split: the sub-groups it aims for and the longest split;
//  - ds_hpg / ds_len / ds_from: attn_dsplit from this many q heads a kv head (the 35B's 8: 64K 1.16 -> 0.94 ms a
//    layer), its keys a split, and below that from position ds_from on discrete cards of the kind (Alchemist 16,384:
//    skipzx-lab's A770 27B at 92K, attention 369.8 / 373.6 -> 307.9 ms, #45; DG1 kept it too, as before), -1 never
//  - q8_k4: attn_q8 on DP4a with K's SLM tile read as uint4 (the plan's k4, bit-identical; Qwen routes only, 4 q heads
//    a sub-group or more: with 3 the form spilled 416 bytes on the laptop): on for
//    Xe-LPG (Meteor Lake, the 35B at 32K: attention 15.6 -> 14.9 s, prompt +1.5 %, 2026-12-06), off elsewhere until a
//    card measures it (the SLM's banks differ by family)
//  - fa_vb: attn_fa reads a value row as two sub-group block reads and writes its output the same way (-DFA_VB, the
//    plan's vb, bit for bit; not in the QSA decode's key split): on for Xe-LPG (Meteor Lake, Qwen4 precise pp4096 A B B A:
//    attention 2,581 -> 1,889 ms, -27 %; 271.8 -> 287.2 tok/s, 2026-12-08) the 140T (with HC_W8 and MOE_Q2_GEMM below, #127)
//    and the B390 (#126, pp16384 +7 %); the B-series since 2026-12-09 (cbetti's B580, #123 comment 7522452694, release
//    .08.05, Linux, Qwen4 precise pp16384, vb 0 / 1 / 1 / 0: attention 4,859.86 / 3,555.52 / 3,550.08 / 4,856.00 ms,
//    -27 %), off elsewhere until a card measures it
struct KindAttn {
  bool fx, q8x;
  int fa_gq, fa_gq_nodpas;
  int fx_sgs, fx_nh;
  bool fx_grf128;
  int fx_pfd;
  bool fx_qre;
  int ps_pns, ps_phg, ps_ptt, ps_tpw, ps_from;
  int dec_sg, dec_smax;
  int ds_hpg, ds_len, ds_from;
  bool q8_k4;
  int fa_gq_linux = 0;
  bool fa_vb = false;
  // (attn_fa's sub-groups a work-group along its rows x splits, 1 / 2 / 4 / 8 / 16: the plan's fz, 2026-12-11. 16 on
  //  every kind until a card measures less (Xe-LPG and Alchemist 1, below): its sub-groups share nothing, so any
  //  value gives the same words)
  int fa_fz = 16;
  // (attn_fa's decode split combined inside attn_fa by its last split to finish, no attn_combine launch: the plan's
  //  fcomb, 2026-12-11. Off on every kind until a card measures it faster)
  bool fa_fcomb = false;
  // (attn_fa's output gated and quantized inside attn_fa, no attn_gate_quant launch: the plan's fgate, 2026-12-11.
  //  Off on every kind until a card measures it faster)
  bool fa_fgate = false;
  // (a prompt chunk, more than 8 rows, that ends past this many keys takes fa_fz too; 0: every chunk at 16. The plan's
  //  fa_fz_from, 2026-12-13)
  int fa_fz_from = 0;
};
// (Alchemist, no 16-lane XMX: attn_q8 on DP4a, attn_dsplit from 16,384 (a discrete card), attn_fa at 1 sub-group a
//  work-group (fz 1) since 2026-12-11: hansong80's A770, #125, A B B A, Qwen4 35B precise tg128 +2.4 % after 512 and
//  +2.6 % after 4K (attention -30 %); bit for bit. Its prompt chunks past 8,192 keys too since 2026-12-13
//  (fa_fz_from): jinjnjn's A770 on Linux, #125, 8K flat, 16K +3.0 %, 32K +6.7 % (attention -17.6 %))
inline constexpr KindAttn kAttnXeHPG{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0,
                                     0, 0, 512, 256, 8, 256, 16384, false, 0, false, 1, false, false, 8192};
// (Xe-LP, an iGPU or DG1: Alchemist's values with attn_fa at 1 q head a sub-group and fz 16)
inline constexpr KindAttn kAttnXeLP{false, false, 1, 1, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, 16384, false};
// (Meteor Lake, the 125H: attn_fa at 1 sub-group a work-group (fz 1) since 2026-12-11, the laptop A B B A: Qwen4 35B
//  precise tg128 +2.7 % after 32K (attention -28 %), ~+2 % after 4K, ~0 after 512; bit for bit. Not the 140T.
//  Prompt chunks that end past 4,096 keys too since 2026-12-13: precise, attention at fz 16 / 1 in a 4K prompt 1.93 /
//  2.24 s, 8K 9.8 / 8.8, 16K 35.8 / 26.5, 32K 101 / 69)
inline constexpr KindAttn kAttnXeLPG{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0,
                                     0, 0, 512, 256, 8, 256, -1, true, 0, true, 1, false, false, 4096};
// (Arrow Lake H, the Arc 140T: Xe-LPG's values without k4, which no 140T has measured; vb since 2026-12-08, #127)
inline constexpr KindAttn kAttnXeLPGPlus{false, false, 2, 2, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false, 0, true};
inline constexpr KindAttn kAttnXmx16{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};
// (Xe3-LPG, the B390: the 16-lane XMX values with vb since 2026-12-08: gee456, #126, Qwen4 pp16384 A B B A on .11,
//  vb=0 409 / 390 -> vb=1 434 / 423 tok/s, about +7 %)
inline constexpr KindAttn kAttnXe3LPG{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false, 0, true};
// (the B-series: the iGPUs' 16-lane XMX values, attn_fa's 8 q heads a sub-group on Linux, fz 8 across decode and prompt)
inline constexpr KindAttn kAttnXe2HPG{true, true, 4, 4, 32, 2, false, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false, 8, true, 8, false, false, 1};
inline constexpr KindAttn kAttnXeHPC{true, true, 4, 4, 32, 2, true, 1, false, 0, 0, 0, 0, 0, 512, 256, 8, 256, -1, false};

// A kind's one-token MoE layer keys (zero/gemm/moe_plan.h, ARC_MOE_PLAN; plan-b60-generation step 2, 2026-12-11)
struct KindMoe {
  // (step 2a: moe_down_q quantizes the slots' h itself, both passes, no moe_quant launch; bit for bit)
  bool qin = false;
};
// (Xe-LPG, the 125H: qin on in both modes since 2026-12-11, gpu_sweep -MoeDec on the laptop's Qwen4 35B-A3B: precise
//  tg +0.9 % / +1.4 % after 512 / 4K past its drift, the fast mode even; the MoE kernels 2-4 % shorter, 40 launches
//  fewer a token; bit for bit. Not the 140T (Xe-LPG+): its owner's -MoeDec first)
inline constexpr KindMoe kMoeXeLPG{true};

struct KindEntry {
  Kind kind;
  bool discrete;  // a card (its own memory): the GEMV rules were measured on cards only
  bool lanes16;   // 16-lane sub-groups only, 64-byte registers: 128 registers hold the XMX GEMM (no spill), and the
                  // GEMV rules of the 16-lane cards apply
  int t1_by_type; // the one-token GEMV's rows by type, not by the thread count: 0 never, N at or below N threads
                  // unless ARC_GEMV_WAVE is set (the B60's die and the B65), -1 always (a Max: one row, ARC_GVROWS=1)
  // the W8 tile's defaults (gemm.cl / gemm_x8.cl): tokens a tile, 16-column groups a work-group, superblocks a split-K
  // piece, rows swept together, token tiles a work-group at most. The same on every kind today; the 140T preset's
  // forms (32 tokens, 2 column groups) are its own, where p140_take takes a GEMM
  int tile_tm, tile_cg, tile_split_sb, tile_rgroup, tile_wgy_max;
  // the experts' defaults (zero/gemm/strategies/expert.h; moved from engine_moe.h and zero/xe2/engine_xe2.h,
  // 2026-12-05): the per-tile kernels' rows a sub-group, gate / up and one token's down projection; moe_gemm's 16-column
  // groups a work-group; moe_gemm's tiles in 128 registers where DPAS is offered (else 256).
  //  - a Data Center GPU Max: 4 / 8 rows and CG 4, hibagus's one-stack Max 1550 sweeps (issue #48, 2026-11-20, main
  //    03c310a, the same logits as the defaults'): the 35B-A3B's generation ARC_MOE_GR_GU=4 + ARC_MOE_GR_DN=8 81.6 ->
  //    88.0 tok/s, its 4K prompt ARC_MOE_GRF=256 + ARC_MOE_CG=4 4,665 -> 5,138;
  //  - B-series, 128 registers since 2026-11-16: a Pro B70's 35B 8K prompt 5,377 / 5,338 -> 5,612 tok/s, +4.4-5.1 %
  //    (joshdev-de, issue #27, release 2026.11.16.12); the same source, another register file. iGPUs keep 256 (the 128
  //    build spilled there), Alchemist and the 140T too (32-byte registers), a Max 256 as measured above
  int moe_gr_gu, moe_gr_dn, moe_cg;
  bool moe_grf128;
  KindAttn attn;  // the attention's defaults (KindAttn above)
  // moe_rg for Q4_K / Q5_K experts too, with their mins (ARC_MOE_RG_KQ; zero/gemm/strategies/expert.h moe_rg_kq_on), the
  // default since 2026-12-08 on Xe-LPG (the laptop's 125H: Qwen4 precise pp4096 +23 %, A B B A) and Alchemist (an A770,
  // #125, 2026-12-07: 592.8 / 592.9 -> 771.7 / 763.4 tok/s, +29.5 %, one pair; an A B B A asked: if it disagrees, off
  // again); KL-checked, not bit for bit (docs/before-after.md 2026-12-08). Since 2026-12-08 also on the B-series (a B60,
  // #121, Linux, Qwen4 UD-IQ4_XS precise: 4K 805 tok/s with KQ, 841 + XMX, 912 + XMX + FOLD, 16K 706 / 733 / 786, A B B
  // A; a B580, #123: the experts' kernels at 4K 5,767 -> 2,964 ms) and Xe3-LPG (a B390, #126, Windows: 276 -> 460 tok/s,
  // +66 %, the experts 9,648 -> 3,696 ms, one order). Since 2026-12-09 also on Lunar Lake (Xe2-LPG; a1ex4's 140V, #128,
  // Windows, 2026.12.07.22, Qwen4 UD-IQ4_XS precise pp4096 --prof: 147.0 -> 279.0 tok/s (+90 %), the experts' kernels
  // 19,414 -> 5,792 ms; with HC_W8 below 304.2 (2.1x); runs in one order, measured on 2026-12-08 and missed then).
  // And on the 140T since 2026-12-09 (tof06, #127 comment 7523858697, release .08.14, Linux, Qwen4 UD-IQ4_XS precise
  // pp4096 A B B A: 203.4 / 202.8 -> 320.9 / 317.1 and 320.8 / 316.4 -> 204.3 / 204.4 tok/s, +57 %; moe_gateup 7,002 ->
  // 1,729 ms, moe_down 4,542 -> 2,050 ms). The owner's driver (26.05) printed a 224-byte spill in moe_rg -DQT=23; ocloc
  // 26.40 arl-h builds that form with -DXCACHE clean at 256 (the resident form without -DRG_IMUL: 30 scratch messages,
  // as before this change). The other kinds until their owners measure it
  bool moe_rg_kq = false;
  // moe_rg's tile slots a half-pass: 16 (whole) on every kind; 8 (decode_moe.cl -DRG_TH=8, ARC_MOE_RG_TH=8; bit for bit)
  // takes the tile in two halves, half the sums live, the weights decoded twice. On the 32-byte-register kinds the whole
  // tile's sums spill with ocloc 26.40 (256 registers, RG_TP 4: arl-h up to 28 scratch messages, dg2-g10 up to 92, mtl-h
  // up to 94; with halves 0 but mtl-h Q4_1, 10 -> 189), but the laptop's 125H, whose driver builds it without a spill,
  // took 205 / 215 -> 168 / 176 tok/s with halves (Qwen4 UD-IQ4_XS pp4096, A B B A, 2026-12-08): 8 here once a 140T or
  // an A770 measures it faster. Not Xe-LP: tgllp spills with both forms
  int moe_rg_th = 16;
  // moe_rg on XMX (ARC_MOE_RG_XMX, zero/xe2/engine_moe_xw.h; bit for bit, checked at each type's first use) and a
  // two-pass model's passes in one launch (ARC_MOE_RG_FOLD, zero/gemm/strategies/expert.h; bit for bit): on the B-series
  // since 2026-12-08 (the B60's numbers above: + XMX +4.5 % / +3.8 %, + FOLD a further +8.4 % / +7.2 % at 4K / 16K, both
  // IQ4_XS and Q4_K on XMX). The switch, 0 or 1, still wins. The default takes XMX only where moe_rg runs anyway (a
  // two-pass model's chunks, chunks under 1,152 tokens, down projections): moe_rg in place of decode + GEMM stays
  // ARC_MOE_RG_XMX=1's (a Pro B70's 35B was slower so, 2026-11-17). Off elsewhere until a card measures them (the
  // B390's owner has an A B B A to run)
  bool moe_rg_xmx = false, moe_rg_fold = false;
  // the HC mixers as int8 GEMMs in two passes (ARC_HC_W8, zero/engine_flashnext.h; KL-checked: Qwen4 precise 0.0038
  // prose / 0.0017 code against f32): on the B-series and Xe3-LPG since 2026-12-08 (a B580, #123: the mixers' kernels at
  // 4K 900 -> 231 ms; a B390, #126: 276 -> 289 tok/s, one order). On Xe-LPG too since the same day: the laptop's 125H,
  // Qwen4 UD-IQ4_XS pp4096 A B B A, fast +7.6 %, precise +10 %; dramaDM's 125H (#129) precise 183.27 -> 199.38 tok/s,
  // the mixers 4,053 -> 620 / 542 ms. On the 140T too since 2026-12-08, with MOE_Q2_GEMM and the attention's vb (tof06,
  // #127, Qwen4 precise pp4096 A B B A on .10, the three together: 177.2 / 178.9 -> 196.9 / 197.7 tok/s, +10.9 %).
  // On Lunar Lake too since 2026-12-09 (a1ex4's 140V, #128, the run above: pp4096 147.0 -> 154.9 tok/s alone (+5.6 %),
  // hc_gemm_f32 2,336 -> 125 ms; with RG_KQ 279.0 -> 304.2). And on Alchemist since 2026-12-10 (an A770, #125, driver
  // 9175, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A: 809.8 / 809.9 -> 846.9 / 848.4 tok/s, +4.7 %, the mixers
  // 654 -> 432 ms; with MOE_Q2_GEMM below 959.1 / 961.6, +18.7 %, 0 spills). Off elsewhere until measured
  bool hc_w8 = false;
  // moe_rg's XMX form on 16 lanes in tiles of 32 / 64 slots (decode_moe.cl -DRG_TM, ARC_MOE_RG_TM; bit for bit, each
  // slot's steps the 16-slot tile's): each weight row decoded once for 32 / 64 slots, not once per 16. 0 scratch
  // messages, ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m / ptl-h, every XMX expert type and the fold. 16 on every kind until
  // a card measures it (item 7 step 1, 2026-12-08). (Last: the rows above are positional; a field put before hc_w8 took
  // its value, the tile 1 and hc_w8 off, caught by the laptop's first-use check)
  int moe_rg_tm = 16;
  // the one-token MoE layer's plan keys (zero/gemm/moe_plan.h, plan-b60-generation step 2): off on every kind (but
  // Xe-LPG's qin, kMoeXeLPG) until the kind's sweep (bench/gpu_sweep -MoeDec) measures one faster. Last, as moe_rg_tm's note asks
  KindMoe moe{};
};

// (one row a kind, in Kind's order)
inline const KindEntry& kind_entry(Kind k) {
  static const KindEntry e[(int)Kind::Count] = {
      {Kind::XeLP, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLP},
      {Kind::XeLPG, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPG, true, 16, false, false, true, 16, kMoeXeLPG},
      {Kind::XeLPGPlus, false, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeLPGPlus, true, 16, false, false, true},
      {Kind::Xe2LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXmx16, true, 16, false, false, true},
      {Kind::Xe3LPG, false, true, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXe3LPG, true, 16, false, false, true},
      {Kind::XeHPG, true, false, 0, 16, 1, 17, 4, 8, 1, 4, 1, false, kAttnXeHPG, true, 16, false, false, true},
      {Kind::Xe2HPG, true, true, 1280, 16, 1, 17, 4, 8, 1, 4, 1, true, kAttnXe2HPG, true, 16, true, true, true},
      {Kind::XeHPC, true, true, -1, 16, 1, 17, 4, 8, 4, 8, 4, false, kAttnXeHPC},
  };
  const int i = (int)k;
  return e[i < 0 || i >= (int)Kind::Count ? 0 : i];
}

// One GPU's defaults: its kind's entry with the facts that vary inside a kind
struct GpuDefaults {
  bool gemv_rules = false;  // the 16-lane cards' GEMV rules (discrete, 16 lanes, DPAS offered)
  int gemv_pf = 0;          // the one-token GEMV's reads ahead: 0 none, 1 -DGEMV_DB (dense), 2 -DGEMV_PF (MoE)
  bool gemv_wave = false;   // the GEMVs' rows by the GPU's thread count (ARC_GEMV_WAVE): 2-8 rows, and ...
  int t1_by_type = 0;       // ... one token unless this says otherwise (KindEntry::t1_by_type, resolved: 0 / 1 / -1)
  bool grf128 = false;      // the GEMMs' and 2-8 rows' GEMVs' default register file (128) where the xe2_ switches are on
  int tile_tm = 16, tile_cg = 1, tile_split_sb = 17, tile_rgroup = 4, tile_wgy_max = 8;
  int moe_gr_gu = 1, moe_gr_dn = 4, moe_cg = 1;  // the experts' (KindEntry's)
  int moe_rl_gu = 1, moe_rl_dn = 1;  // one token's row groups a sub-group (ARC_MOE_RL_GU / _DN; 1 on every kind until measured)
  // the HC models' (Qwen4, Flash Next) one-token experts, where they differ from the above (0: as above): the down
  // projection's row groups (both modes), gate / up's rows a sub-group in two passes (the precise mode) and its row
  // groups in one (the fast mode). Set for the B-series in defaults_for; ARC_MOE_* still win
  int moe_hc_rl_dn = 0, moe_hc_gr_gu_2p = 0, moe_hc_rl_gu_1p = 0;
  bool moe_hc_rl_gu_any = false;  // moe_hc_rl_gu_1p for every expert type, not only the codebook ones (by threads)
  int gemv_v_rows = 0;      // dense models, one token: gemv_v's rows a sub-group, as ARC_GVROWS (0: by type)
  bool gemv_grf256 = false;  // the one-token GEMV in 256 registers, as ARC_GEMV_GRF=256
  bool rope_tab = false;     // the Qwen attention's rotary angles from one table a pass, as ARC_ROPE_TAB=1
  bool hc_down_wave = false;  // the HC models' one-token hc_down1 without its last work-group, as ARC_HC_DOWN_WAVE=1
  int ink_gemv_pf = 0;       // gemv_pf for Inkling 2
  int ink_dec_kb = 4;        // Inkling's ink_attn_dec: keys loaded at a time, as ARC_INK_ATTN_DEC_KB
  bool moe_grf128 = false;  // moe_gemm's tiles in 128 registers: the entry's, where DPAS is offered
  // the W8 tile's layouts with mins (gemm.cl QTYPE 102 / 103) at their former tokens a step (TP 16 / 8): the kinds with
  // 64-byte registers (the entry's lanes16), where those forms never spilled (ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m /
  // ptl-h), so the smaller TP that removes the 32-byte-register kinds' spill (2026-12-07) would only be an unmeasured
  // speed change there; gemm.cl -DW8M_TP_KEEP. At 256 registers only: the discrete cards' 128 spilled with it
  // (gemm_kernel, 2026-12-08)
  bool w8min_tp_keep = false;
  bool moe_rg_kq = false;  // (KindEntry::moe_rg_kq)
  int moe_rg_th = 16;      // (KindEntry::moe_rg_th)
  int moe_rg_tm = 16;      // (KindEntry::moe_rg_tm)
  bool moe_rg_xmx = false, moe_rg_fold = false, hc_w8 = false;  // (KindEntry's)
  bool moe_q2_gemm = false;  // a two-pass model's long chunks' gate / up through decode + GEMM (expert.h q2gemm): Xe-LPG,
                             // and the 140T since 2026-12-08 (#127, with hc_w8 and vb: +10.9 % precise pp4096), Alchemist
                             // since 2026-12-10 (an A770, #125, pp4096 A B B A: +12.6 %; with hc_w8 +18.7 %)
  bool moe_q2_down = false;  // ... and their Q4_K / Q5_K down projection, with its mins (expert.h q2dn, ARC_MOE_Q2_DOWN)

  // decode_w8_sb (decode.cl) with its superblock loops unrolled (-DW8_UNROLL; ARC_W8SB_UNROLL=0 / 1): on the kinds with
  // 64-byte registers (lanes16), where the rolled loops read the superblock's copy at run-time offsets and it went to
  // private memory, ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h: Q6_K 22, IQ4_XS 18, Q4_K with mins 34, requantized
  // Q4_K 82, Q2_K 62 scratch messages, at 128 or 256 alike; unrolled 0 (Q3_K, Q5_K, IQ types, Q4_1, XCACHE included),
  // but requantized Q4_K / Q2_K 15-22 at 128 on bmg / lnl-m, 0 at 256 (ptl-h 0 at 128, 2-19 at 256): w8sb_q4k256 builds
  // those forms at 256. The 32-byte-register kinds keep the rolled loops
  // (unrolled, mtl-h / dg2-g10 spill 14-16 in requantized Q4_K, rolled 0). 2026-12-08
  bool w8sb_unroll = false, w8sb_q4k256 = false;
  // prompt chunks (over 8 rows) at 256 registers, as the GEMMs around them; ARC_PROMPT_GRF=128 / 256: neither / both
  // on any kind. Bit for bit, 2026-12-11.
  // w8dec_grf256: the W8 decode (decode_w8_sb / _sl / _vb) of every type: Alchemist and the 140T. An A770 (#125, the
  // 27B IQ3_S pp4096): 52.4 -> 15.9 ms; Qwen4 fast 551 -> 475 ms. A 140T (#127): the 27B 160.9 -> 92.0 ms, Qwen4 fast
  // 1,317 -> 941 ms.
  // chunk_grf256: gated_norm_quant, conv_state_update and hc_gate_mean_quant: Alchemist. The first two are in the
  // owner's list that took the 27B's pp4096 1,831 -> 1,940 tok/s, their own part not measured; the third took Qwen4's
  // hc_mix 78.7 -> 68.7 ms precise, 74.6 -> 62.6 fast (#125)
  bool w8dec_grf256 = false, chunk_grf256 = false;

  // the per-tile expert kernels' (moe_gateup_q / moe_down_q) smaller forms at 256 registers where they spill at 128:
  // the 140T and Alchemist (32-byte registers; their owners' driver 26.40 spills these forms, an A770's logs #125). Not
  // Xe-LPG: the laptop's 125H (Windows driver 9175) took Qwen4 fast pp512 at 128-token chunks 203.6 / 207.7 -> 196.7 /
  // 195.2 tok/s with them (A B B A, 2026-12-08); ARC_MOE_SMALL_GRF=256 there to try. Not Xe-LP (no 256 mode). Which
  // forms: zero/gemm/strategies/expert.h, 2026-12-08
  // (the 140T since 2026-12-09: only the prompt chunks' tiles, moe_small256_chunks. Its forms of 1-8 tokens (-DGU_TWO,
  //  generation and MTP) at 128: ocloc 26.40 arl-h, IQ4_XS / Q4_K / Q5_K / Q6_K / IQ4_NL / IQ3_S / Q8_0, TM 1-8, with
  //  and without -DXCACHE / -DASCT, 1 and 4 down rows: 0 scratch messages, every one; without -DGU_TWO (a chunk's
  //  tiles) the K-quants' TM 4 / 8 and every TM 8 down tile spill 5-174. tof06's 140T (#127, comments 7512632045 /
  //  7513720836, release .05, Linux, Qwen4 fast, --chunk 128, default / 128 / 128 / default): tg16 13.24 / 17.26 /
  //  16.61 / 14.76 tok/s, --mtp --n 256 16.12 / 17.98 / 17.55 / 16.50; pp within noise. Bit for bit)
  bool moe_small256 = false;
  bool moe_small256_chunks = false;

  // precise mode's one-token expert tile (moe_gateup_q / moe_down_q -DQ2F -DTM=1) at 128 registers for the types that
  // spill nothing there (expert.h q2f_t1_fits128), instead of 256: Xe-LPG and the 140T. The laptop's 125H, Qwen4 35B
  // UD-IQ4_XS: IQ4_XS gate / up 448 / 443 -> 407 / 406 ms over 64 tokens (half the threads at 256; every 256 form
  // tried was slower, docs/kernel-limits.md). The 140T follows the 125H until its owner measures it (#127). ARC_MOE_Q2F_GRF=256 / fit: as
  // before / the 128 form on any kind. 2026-12-09
  // (Lunar Lake (Xe2-LPG) too since 2026-12-09: a 140V's -Grf sweep (#128, driver 26.40, Qwen4 UD-IQ3_S precise,
  //  A B B A): generation's moe_down 221.5 -> 181.9 ms and moe_gateup 298.2 -> 277.3 ms over 64 tokens)
  // (Alchemist too since 2026-12-10: an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise --bench-pp 512 --n 128 --prof-gen
  //  A B B A: tg128 34.64 / 35.44 -> 36.72 / 36.15 tok/s (+4.0 % mean, +2.8 % against the warm A2), moe_gateup
  //  251.5 -> 225.5 / 222.7 ms (-10.9 %), bit-identical SHA256, 0 spills; gpu_sweep -Grf: moe_gateup_q -12.1 % at 128)
  bool q2f_fit = false;
  // moe_rg (a prompt chunk's experts, DP4a) at 128 registers instead of 256: Lunar Lake (Xe2-LPG). Every form fits 128
  // there with the same code (ocloc 26.40 lnl-m, IQ3_S / IQ2_S / IQ4_XS / IQ4_NL / Q4_K / Q5_K / Q6_K / Q8_0, with and
  // without -DRG_IMUL and -DXCACHE: 0 scratch messages at both), so 256 only halved the threads a core. A 140V (#128, Qwen4
  // UD-IQ3_S precise pp4096, A B B A with the -Grf sweep's list): moe_gateup 6,661 / 6,652 -> 5,133 / 5,086 ms and
  // moe_down 4,095 / 4,118 -> 3,047 / 3,026 ms, pp4096 195.5 -> 221.6 tok/s (+13 %). Bit for bit: the register file
  // only. Not the XMX form, the folded passes or Inkling's up pass (not checked at 128). ARC_MOE_RG_GRF=256 / 128: 256
  // as before / 128 on any kind
  bool moe_rg_grf128 = false;
  // the per-tile expert kernels' prompt tiles (moe_gateup_q / moe_down_q, TM 4-16) at 128 registers for the types
  // checked there: Lunar Lake (expert.h plan_experts tile_fit has the scan and a1ex4's numbers). Bit for bit
  bool moe_tiles128 = false;
  // the 2-8 row GEMV gemv_mt (not gemv_mt_v) at 256 registers from rows x tokens of this many on (0: never): the
  // B-series, 15 (2026-12-09). catduckgnaf's B50 (#154, the kit's MTP set, 27B IQ3_S): gemv_mt -DQT=10 -DGROWS=5 at
  // TB 3-7 spilled 960-2,304 bytes a thread at 128, QT=12 960-1,600, and .09's rebuild then built each twice. Ocloc
  // 26.40 bmg-g21: 0 scratch messages at 256 for every one; at 128 none below rows x tokens 15, and from 15 on all but
  // four forms spill (QT 10 / 12 / 13 / 14 / 20, rows 1-5, tokens 2-8)
  int gemv_mt_grf256_from = 0;
  // the same for gemv_mt_v (one pass; the fused two-pass form keeps 128, measured faster for MTP on a B60): the
  // B-series, 20 (2026-12-10). Ocloc 26.40 bmg-g21 gives it 0 scratch messages at 128, but manoreken2's B60 (#121,
  // .10.01, Windows, the 27B GSQ IQ3_S --mtp --spill-scan) printed 22 forms spilling 128-1,920 bytes a thread, all
  // -DGROWS=5 at TB 4-8 (QT 16-29), and catduckgnaf's B50 (#154) QT 16-22 at TB 5-7: from rows x tokens 20 on
  int gemv_mt_v_grf256_from = 0;
};
inline GpuDefaults defaults_for(Kind k, bool dpas, int threads, bool moe) {
  const KindEntry& e = kind_entry(k);
  GpuDefaults d;
  d.gemv_rules = e.discrete && e.lanes16 && dpas;
  // (Alchemist's dense models too, 2026-12-13, though the 8-lane cards have no GEMV rules: an A770 (lact-lab, #125),
  //  ARC_GEMV_DB=1 against the default, tg128, the same logits: the 9B +3.0 %, the 27B GSQ IQ3_S +0.3-1.1 %. The
  //  prefetch (2) is slower there, 5.8 % on the 27B. MoE models not measured: off, but Inkling 2, below.
  //  The fused two-pass form and tiled IQ3_S rows spill with it (ocloc 26.40) and were part of what was measured)
  d.gemv_pf = d.gemv_rules ? (moe ? 2 : 1) : k == Kind::XeHPG && !moe ? 1 : 0;
  d.gemv_wave = d.gemv_rules;
  // (1: by type unless ARC_GEMV_WAVE is set, on the cards with the GEMV rules; -1: by type always, DPAS or not, the
  //  wave forced or not, as xehpc_on was)
  d.t1_by_type = e.t1_by_type < 0 ? -1
                 : d.gemv_rules && e.t1_by_type > 0 && threads > 0 && threads <= e.t1_by_type ? 1 : 0;
  d.grf128 = e.lanes16;
  d.tile_tm = e.tile_tm, d.tile_cg = e.tile_cg, d.tile_split_sb = e.tile_split_sb, d.tile_rgroup = e.tile_rgroup;
  d.tile_wgy_max = e.tile_wgy_max;
  d.moe_gr_gu = e.moe_gr_gu, d.moe_gr_dn = e.moe_gr_dn, d.moe_cg = e.moe_cg;
  d.moe_grf128 = e.moe_grf128 && dpas;
  d.w8min_tp_keep = e.lanes16;
  d.moe_rg_kq = e.moe_rg_kq;
  d.moe_rg_th = e.moe_rg_th;
  d.moe_rg_tm = e.moe_rg_tm;
  d.moe_rg_xmx = e.moe_rg_xmx, d.moe_rg_fold = e.moe_rg_fold, d.hc_w8 = e.hc_w8;
  // (Xe-LPG, 2026-12-08: the laptop's 125H, Qwen4 UD-IQ4_XS precise mode pp4096 A B B A 238.4 -> 279.2 tok/s, its
  //  IQ4_XS gate / up 4,913 -> 1,808 ms plus 676 ms of decode_w8, KL against f32 as moe_rg's; the 140T too, #127.
  //  Alchemist since 2026-12-10: an A770, #125, driver 9175, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A
  //  810.4 / 809.3 -> 912.7 / 911.8 tok/s (+12.6 %), moe_gateup 1,569 -> 733 ms plus decode_w8 18.5 -> 317 ms,
  //  bit-identical SHA256 on a 1,998-token prompt; with HC_W8 959.1 / 961.6 tok/s (+18.7 %), 0 spills. The other
  //  kinds unmeasured)
  d.moe_q2_gemm = k == Kind::XeLPG || k == Kind::XeLPGPlus || k == Kind::XeHPG;
  d.gemv_mt_grf256_from = k == Kind::Xe2HPG ? 15 : 0;
  d.gemv_mt_v_grf256_from = k == Kind::Xe2HPG ? 20 : 0;
  // (the B-series, 2026-12-10, #121: three B60s agree; metalchef1's A B B A of the combination, Qwen4 UD-IQ4_XS
  //  precise, generation +1.6 %. Precise: ARC_MOE_GR_GU=4 + ARC_MOE_RL_DN=4; fast: ARC_MOE_RL_GU=4 + ARC_MOE_RL_DN=4,
  //  not GR_GU=4, whose one-pass form spilled at 128 registers there. One token only (GR_GU's switch also sets the
  //  prompt tiles' rows; this default does not). Bit for bit on the laptop (docs/before-after.md 2026-12-10). From
  //  1,280 threads up only, since 2026-12-13: a Pro B50 (1,024) lost 3.3 % of precise generation (catduckgnaf, #124).
  //  The B570 (1,152) falls on that side too, not measured; a count not known keeps 4.
  //  The fast gate / up by thread count since 2026-12-12: with R 4 a token's launch is 1,024 sub-groups, 0.8 of a
  //  B60's 1,280 threads and 0.5 of a B70's 2,048. Qwen4 UD-Q4_K_XL, moe_gateup over 128 tokens, R 4 against R 1: a
  //  B60 177.7 / 201.6 ms (skipzx-lab, #122), a B70 238 / 168 ms, and 174 / 163 on UD-IQ4_XS (WitcherWanderer, #122).
  //  So R 4 for every type up to 1,280 threads; above, only for the codebook types, as before: unmeasured there)
  if (k == Kind::Xe2HPG) {
    const int precise_rows = threads <= 0 || threads >= 1280 ? 4 : 0;
    d.moe_hc_rl_dn = precise_rows, d.moe_hc_gr_gu_2p = precise_rows, d.moe_hc_rl_gu_1p = 4;
    d.moe_hc_rl_gu_any = threads > 0 && threads <= 1280;
  }
  // (Alchemist, 2026-12-12, the 27B GSQ IQ3_S tg128, A B B A, #125: 22.80 -> 23.06 tok/s (lact-lab, Windows), 22.52 ->
  //  22.80 (skipzx-lab, Linux), kernels batched as by default. Dense models only: hansong80's
  //  Qwen4 the same either way)
  d.gemv_v_rows = k == Kind::XeHPG ? 2 : 0;
  // (the 140T / 130T, 2026-12-12, A B B A, #127: Qwen4 fast UD-Q4_K_XL 18.38 -> 18.90 tok/s (pengsolaris, Linux),
  //  UD-IQ4_XS about +9.7 % and the 27B GSQ IQ3_S about +5 % (tof06, Windows). Slower on the B-series and a Max)
  d.gemv_grf256 = k == Kind::XeLPGPlus;
  // (Alchemist and the B-series, 2026-12-12, tg128, the switch off / on: an A770's 27B 22.60 / 22.55 -> 23.16 / 23.17
  //  tok/s (lact-lab, #125), a Pro B60's Qwen4 precise 65.57 -> 66.30 (MaineTim, #121). The other B-series cards are
  //  not measured. Off on the iGPUs: no change on the laptop's 125H)
  d.rope_tab = k == Kind::XeHPG || k == Kind::Xe2HPG;
  // (the B-series above 1,280 hardware threads, 2026-12-13: hc_down1 as 2,048 sub-groups a launch instead of 2,176, a
  //  Pro B70's 2,048 threads. Its Qwen4 UD-Q4_K_XL, fast, plain: 100.42 / 100.47 -> 101.35-101.54 tok/s
  //  (WitcherWanderer, #122). Not measured on another kind)
  d.hc_down_wave = k == Kind::Xe2HPG && threads > 1280;
  // (Inkling 2 on Alchemist, 2026-12-12, skipzx-lab's A770, GSQ-RCO IQ3_S, each alternated twice, bit for bit. The
  //  GEMV's window ahead, though the 8-lane cards have no GEMV rules: tg128 after 512 40.00 / 40.09 -> 41.39 / 41.37
  //  tok/s; ARC_GEMV_PF=1 40.36, ARC_GEMV_DEEP=4 / 8 39.17 / 38.09, which spill at 128 registers there. 3 keys at a
  //  time instead of 4: ink_attn_dec after 512 263 -> 231 ms over 128 tokens; 6 spills 1,216 bytes)
  d.ink_gemv_pf = k == Kind::XeHPG ? 1 : d.gemv_pf;
  d.ink_dec_kb = k == Kind::XeHPG ? 3 : 4;

  d.w8sb_unroll = e.lanes16;
  d.w8sb_q4k256 = e.lanes16 && k != Kind::Xe3LPG;
  d.w8dec_grf256 = k == Kind::XeHPG || k == Kind::XeLPGPlus;
  d.chunk_grf256 = k == Kind::XeHPG;

  d.moe_small256 = k == Kind::XeHPG;
  d.moe_small256_chunks = k == Kind::XeLPGPlus;
  d.q2f_fit = k == Kind::XeLPG || k == Kind::XeLPGPlus || k == Kind::Xe2LPG || k == Kind::XeHPG;
  d.moe_rg_grf128 = k == Kind::Xe2LPG;
  d.moe_tiles128 = k == Kind::Xe2LPG;
  return d;
}

}  // namespace gemm

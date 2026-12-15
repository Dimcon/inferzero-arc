// Part of the decode kernels (zero/kernels/decode*.cl, KernelParts in zero/clrt.h): built after decode.cl, whose
// decoders it uses. The mixture-of-experts kernels on the raw GGUF expert rows (single tokens and prompt chunks).
#ifdef IQ3T
#error "IQ3T: the experts keep the plain layout (ARC_IQ3S_TILE repacks dense weights only)"
#endif

// -DMOE_SITU (Inkling 2, I1.7 step 3, docs/inkling2.md): the experts' activation is situ, not SwiGLU, and the expert's
// gate-up scale (esc_gu[e], the layer's ffn_gate_up_exps.scale: one f32 an expert) multiplies the gate and the up
// output before it, as llama.cpp's build_lora_mm_id does and ops_inkling.cl ink_situ: situ(g, u) = SITU_B tanh(g /
// SITU_B) sigmoid(g) x SITU_LB tanh(u / SITU_LB) (SITU_LB 0: u as it is). -DSITU_B / -DSITU_LB as float literals.
// The table is the kernels' last argument (SITU_ARG), so every other model's arguments stay where they are
#ifdef MOE_SITU
#if !defined(SITU_B) || !defined(SITU_LB)
#error "MOE_SITU needs -DSITU_B and -DSITU_LB"
#endif
#define SITU_ARG , __global const float* esc_gu
inline float situ_act(float g, float u) {
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
}
#else
#define SITU_ARG
#endif

// ---- Mixture-of-experts on standard GGUF expert tensors (Unsloth / llama.cpp quantizations of Qwen3.5 / 3.6 MoE):
// the expert matrices [NE][N][K] of one type, in the GPU raw form. Same slots and tiles as kernels/moe.cl (tiles of
// up to TM slots of one expert); each sub-group computes GROWS rows of the tile's expert for its TM slots, decoding
// the weights as gemv does (two superblocks per step staged in local memory, lane l decodes 32-block l % 8 of the
// superblock l / 8). Only types without per-block mins (the IQ types, Q6_K, Q8_0, Q4_0).
// grid (ceil(rows / GROWS) * 16 rounded to 256, max_tiles), local (256, 1).
#ifdef MOE_Q
#ifndef TM
#define TM 8
#endif
#if QT == Q2_K || QT == Q4_K || QT == Q5_K
#define MOE_MIN 1  // (types with per-block mins: the activation sums per 16 are computed here, there is no absum)
#endif
// (types with a vector decoder, vblock: the block is read straight into registers instead of a staged window)
// (-DMOE_VB_KQ, Spec 0003 Track A: Q4_K / Q5_K decode TM 1 through vblock / MOE_T1 instead of SLM window + barriers)
#if (VB_TYPE || defined(GRID_OFF) || (defined(MOE_VB_KQ) && (QT == Q4_K || QT == Q5_K))) && !defined(MOE_WINDOW)
#define MOE_VB 1
#endif
inline void moe_stage(__local uint* lgrid, __local uint* laux, __global const uint* tabs) {
#ifdef GRID_OFF
  for (int i = get_local_id(0); i < GRID_N; i += get_local_size(0)) lgrid[i] = tabs[GRID_OFF + i];
#endif
#ifdef AUX_OFF
  for (int i = get_local_id(0); i < AUX_N; i += get_local_size(0)) laux[i] = tabs[AUX_OFF + i];
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
}
#ifdef GRID_OFF
#define MOE_LGRID __local uint lgrid[GRID_N];
#define MOE_GRID ((const uint*)lgrid)
#else
#define MOE_LGRID __local uint lgrid[1];
#define MOE_GRID ((const uint*)tabs)
#endif
#ifdef AUX_OFF
#define MOE_LAUX __local uint laux[AUX_N];
#define MOE_AUX ((const uint*)laux)
#else
#define MOE_LAUX __local uint laux[1];
#define MOE_AUX ((const uint*)tabs)
#endif

// dot of the lane's decoded block w (sc0 / sc1 halves) with an int8 activation block a8
inline int moe_dot(uint8 a8, const uint* w, int sc0, int sc1) {
  int lo = dot_4x8packed_ss_int(a8.s0, w[0]);
  lo += dot_4x8packed_ss_int(a8.s1, w[1]);
  lo += dot_4x8packed_ss_int(a8.s2, w[2]);
  lo += dot_4x8packed_ss_int(a8.s3, w[3]);
  int hi = dot_4x8packed_ss_int(a8.s4, w[4]);
  hi += dot_4x8packed_ss_int(a8.s5, w[5]);
  hi += dot_4x8packed_ss_int(a8.s6, w[6]);
  hi += dot_4x8packed_ss_int(a8.s7, w[7]);
  return IMUL16(sc0) * lo + IMUL16(sc1) * hi;
}
// d * (scaled dot) - dmin * (mins x activation sums): the lane's block term before the activation scale
inline float moe_term(uint8 a8, const uint* w, float d, float dmin, int sc0, int sc1, int mn0, int mn1) {
#ifdef MOE_MIN
  const uint one = 0x01010101u;
  int slo = dot_4x8packed_ss_int(a8.s0, one), shi = dot_4x8packed_ss_int(a8.s4, one);
  slo += dot_4x8packed_ss_int(a8.s1, one);
  slo += dot_4x8packed_ss_int(a8.s2, one);
  slo += dot_4x8packed_ss_int(a8.s3, one);
  shi += dot_4x8packed_ss_int(a8.s5, one);
  shi += dot_4x8packed_ss_int(a8.s6, one);
  shi += dot_4x8packed_ss_int(a8.s7, one);
  return d * (float)moe_dot(a8, w, sc0, sc1) - dmin * (float)(mn0 * slo + mn1 * shi);
#elif defined(NV16)
  // (NVFP4 exact per 16, decode.cl NV16: decode32 gives the codes as they are, d the scale of values 0..15 and dmin
  //  that of 16..31; each half's DP4a sum times its own scale, no fold)
  int lo = dot_4x8packed_ss_int(a8.s0, w[0]);
  lo += dot_4x8packed_ss_int(a8.s1, w[1]);
  lo += dot_4x8packed_ss_int(a8.s2, w[2]);
  lo += dot_4x8packed_ss_int(a8.s3, w[3]);
  int hi = dot_4x8packed_ss_int(a8.s4, w[4]);
  hi += dot_4x8packed_ss_int(a8.s5, w[5]);
  hi += dot_4x8packed_ss_int(a8.s6, w[6]);
  hi += dot_4x8packed_ss_int(a8.s7, w[7]);
  return d * (float)lo + dmin * (float)hi;
#else
  return d * (float)moe_dot(a8, w, sc0, sc1);
#endif
}

#ifndef HLD  // row stride of h (Flash Next: F = 640 rows, stored in rows of 768 for the padded down projection)
#define HLD F
#endif
// h[slot][F] = silu(x W_gate_e^T) * (x W_up_e^T); x rows are the slots' tokens (aq [token][K], per-32 scales asc
// [K/32][M]); rg / ru: [NE * F] rows of K.
// One slot per tile (TM 1, token generation) with the vector decoders: the slot's token, its activation row and
// the lanes' row pointers are fixed before the loop, and each step loads the lane's activation block before the
// weights are decoded, so its latency overlaps the weight loads (same terms, same order: bit-identical).
#if TM == 1 && defined(MOE_VB)
#define MOE_T1 1
#endif
#ifndef DN_PACK
#define DN_PACK 1
#endif
#ifndef GU_ORDER
#define GU_ORDER 1  // 1: gate decoded and accumulated before the up block is decoded (fewer live registers)
#endif
// GU_TWO (ARC_MOE_GU2=1, 2026-11-29): the tiles (not the TM 1 vector-decoder form) in passes over K, the gate's sums
// first (reduced, slot m's kept by lane m), then the up's: one decoded block and GU_MC slots' sums live at a time, so
// they fit 128 registers on Xe-LPG (32-byte registers; one pass spilled 45-166 scratch messages at TM 16 / 8 on mtl,
// ocloc 26.40, and 51 for Q5_K at TM 1, which takes this path). Same terms in the same order: bit-identical; the
// tile's activations are read again each pass (from cache). Not with Q2F (256 registers there).
// GU_MC: the slots one pass takes (each chunk decodes the expert's blocks again, from cache; TM 16 in chunks of 4:
// 8 passes). ocloc 26.40, IQ4_XS / Q5_K / Q8_0 at TM 16 and 8, one row a sub-group: chunks of 4 spill nothing on mtl,
// arl-h, dg2-g10 and bmg-g21; chunks of 8 still spilled 4-40 messages at TM 8. With GROWS rows, 4 / GROWS slots.
#if defined(GU_TWO) && (defined(MOE_T1) || defined(Q2F) || TM > 16)
#undef GU_TWO
#endif
#ifndef GU_MC  // (4 / GROWS slots: down's 4-row form for 2..8 tokens, Q5_K TM 8, spilled 48 messages on mtl at 2, none at 1)
#define GU_MC (TM <= 2 || GROWS >= 4 ? 1 : TM < 4 / GROWS ? TM : 4 / GROWS)
#elif GU_MC > TM  // (ARC_MOE_GU_MC, a power of two up to 16: no more than the tile's slots)
#undef GU_MC
#define GU_MC TM
#endif
#if defined(GU_TWO) && (TM % GU_MC != 0)
#error GU_MC must divide TM
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_gateup_q(__global const uchar* rg, __global const uchar* ru, int F, int K, __global const uint* tabs,
                           __global const char* aq, __global const float* asc, int M, __global const int* tiles,
                           __global const int* stok, __global float* h XARGS_GU SITU_ARG) {
  __local uint win_all[16][WIN_CALLS * 16];
  // (win_all holds 16 sub-groups' windows: the launches use work-groups of 256 or 64. A larger group would share
  //  windows, a silent race: it returns instead. Audit 2026-11-12 #7; uniform over the group, before any barrier)
  if (get_num_sub_groups() > 16) return;
  __local uint* win = win_all[get_sub_group_id() & 15];
  MOE_LGRID
  MOE_LAUX
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;  // (uniform over the work-group)
#ifdef MOE_VB
  __local uint kt[VB_TABLES];
  vb_tables(kt, tabs);
#else
  moe_stage(lgrid, laux, tabs);
#endif
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int lane = get_sub_group_local_id(), nsb = K / 256;
  __global const uchar* eg = XBASE(rg, xog, e, F);
  __global const uchar* eu = XBASE(ru, xou, e, F);
  // (-DGU_RL=R: a sub-group takes R groups of GROWS rows in turn, the grid R times smaller, so a work-group stages its
  //  decode tables (a work-group barrier) once for R times the rows. Each row's terms, order and store as before:
  //  bit-identical. The host sets it for one token only (TM 1); any path takes it, so the grid always matches)
#if defined(GU_RL) && GU_RL > 1
  for (int rl = 0; rl < GU_RL; ++rl) {
    const int n0 = ((int)(get_global_id(0) / 16) * GU_RL + rl) * GROWS;
    if (n0 >= F) break;  // (uniform over the sub-group)
#else
  {
    const int n0 = (get_global_id(0) / 16) * GROWS;
#endif
  float ag[GROWS][TM], au[GROWS][TM];
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) ag[r][m] = au[r][m] = 0.0f;
#ifdef Q2F  // (two-pass mode: the residual's terms, from the same decoded blocks; see Q2F above)
  float bg[GROWS][TM], bu[GROWS][TM];
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) bg[r][m] = bu[r][m] = 0.0f;
#endif
#ifdef MOE_T1
  {
    const int tok = stok[r0], hs = lane / 8, ib = lane % 8;
    __global const uint* ap = (__global const uint*)(aq + (size_t)tok * K);
    __global const float* sap = asc + tok;
#ifdef Q2F
    __global const uint* ap2 = (__global const uint*)(aq + Q2_AQ + (size_t)tok * K);
    __global const float* sap2 = asc + Q2_SC + tok;
#endif
    __global const uchar* pg[GROWS];
    __global const uchar* pu[GROWS];
#pragma unroll
    for (int r = 0; r < GROWS; ++r) {
      const int n = min(n0 + r, F - 1);
      pg[r] = XR(eg, n, 0);
      pu[r] = XR(eu, n, 0);
    }
    for (int sp = 0; sp < nsb; sp += 2) {
      const bool has = sp + hs < nsb;
      const int sbi = has ? sp + hs : sp, bc = sbi * 8 + ib;  // (a lane past the row: superblock sp, a8 = sa = 0)
      uint8 a8 = vload8(0, ap + 8 * bc);
      float sa = sap[(size_t)bc * M];
      a8 = has ? a8 : (uint8)0;
      sa = has ? sa : 0.0f;
#ifdef Q2F
      uint8 r8 = vload8(0, ap2 + 8 * bc);
      float sr = sap2[(size_t)bc * M];
      r8 = has ? r8 : (uint8)0;
      sr = has ? sr : 0.0f;
#endif
#pragma unroll
      for (int r = 0; r < GROWS; ++r) {
        uint wg[8], wu[8];
        int gs0, gs1, us0, us1, gm0 = 0, gm1 = 0, um0 = 0, um1 = 0;
        float dg, du, gdmin = 0.0f, udmin = 0.0f;
        vblock(pg[r] + sbi * BBP, ib, kt, wg, &dg, &gdmin, &gs0, &gs1, &gm0, &gm1);
#if GU_ORDER
        ag[r][0] += sa * moe_term(a8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#ifdef Q2F
        bg[r][0] += sr * moe_term(r8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#endif
#endif
        vblock(pu[r] + sbi * BBP, ib, kt, wu, &du, &udmin, &us0, &us1, &um0, &um1);
#if !GU_ORDER
        ag[r][0] += sa * moe_term(a8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#ifdef Q2F
        bg[r][0] += sr * moe_term(r8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#endif
#endif
        au[r][0] += sa * moe_term(a8, wu, du, udmin, us0, us1, um0, um1);
#ifdef Q2F
        bu[r][0] += sr * moe_term(r8, wu, du, udmin, us0, us1, um0, um1);
#endif
      }
    }
  }
#elif defined(GU_TWO)
  float gk[GROWS];  // (lane m: slot m's reduced gate sum)
#pragma unroll
  for (int r = 0; r < GROWS; ++r) gk[r] = 0.0f;
#pragma unroll 1
  for (int pp = 0; pp < 2 * (TM / GU_MC); ++pp) {
    const int pass = pp / (TM / GU_MC), m0 = (pp % (TM / GU_MC)) * GU_MC;  // (gate's chunks of slots, then up's)
    if (m0 >= nr) continue;  // (uniform: a chunk past the tile's slots)
    __global const uchar* ew = pass ? eu : eg;
    float acc[GROWS][GU_MC];
#pragma unroll
    for (int r = 0; r < GROWS; ++r)
#pragma unroll
      for (int j = 0; j < GU_MC; ++j) acc[r][j] = 0.0f;
    for (int sp = 0; sp < nsb; sp += 2) {
      const int b = sp * 8 + lane;
      const bool has = sp + lane / 8 < nsb;
#pragma unroll
      for (int r = 0; r < GROWS; ++r) {
        const int n = min(n0 + r, F - 1);
        uint w[8];
        int s0, s1, mn0 = 0, mn1 = 0;
        float d, dmin = 0.0f;
#ifdef MOE_VB
        {
          const int sbi = has ? sp + lane / 8 : sp;
          vblock(XR(ew, n, sbi), lane % 8, kt, w, &d, &dmin, &s0, &s1, &mn0, &mn1);
        }
#else
        {
          __global const uint* src = (__global const uint*)XR(ew, n, sp);
#pragma unroll
          for (int c = 0; c < WIN_CALLS; ++c) win[c * 16 + lane] = intel_sub_group_block_read(src + c * 16);
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
          decode32((const uchar*)win + (has ? lane / 8 : 0) * BBP, lane % 8, MOE_GRID, MOE_AUX, w, &s0, &s1, &mn0, &mn1, &d, &dmin);
          sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
#endif
#pragma unroll
        for (int j = 0; j < GU_MC; ++j) {
          const int m = m0 + j;
          if (m < nr) {
            const int tok = stok[r0 + m];
            const uint8 a8 = has ? vload8(0, (__global const uint*)(aq + (size_t)tok * K + 32 * b)) : (uint8)0;
#ifdef ASCT
            const float sa = has ? asc[(size_t)tok * (K / 32) + b] : 0.0f;
#else
            const float sa = has ? asc[(size_t)b * M + tok] : 0.0f;
#endif
            acc[r][j] += sa * moe_term(a8, w, d, dmin, s0, s1, mn0, mn1);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < GROWS; ++r)
#pragma unroll
      for (int j = 0; j < GU_MC; ++j) {
        const int m = m0 + j;
        const float s = sub_group_reduce_add(acc[r][j]);
        if (pass == 0) {
          gk[r] = lane == m ? s : gk[r];
        } else {
          const float g = sub_group_broadcast(gk[r], m), u = s;
          const int n = n0 + r;
#if defined(MOE_SITU)  // (as below)
          if (lane == 0 && n < F && m < nr) {
            const float es = esc_gu[e];
            h[(size_t)(r0 + m) * HLD + n] = situ_act(g * es, u * es);
          }
#elif defined(MOE_GELU)
          if (lane == 0 && n < F && m < nr)
            h[(size_t)(r0 + m) * HLD + n] = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
#elif defined(SWI_CLAMP)
          if (lane == 0 && n < F && m < nr) {
            const float gc = fmin(g, SWI_CLAMP), uc = clamp(u, -SWI_CLAMP, SWI_CLAMP);
            h[(size_t)(r0 + m) * HLD + n] = gc / (1.0f + exp(-gc)) * uc;
          }
#else
          if (lane == 0 && n < F && m < nr) h[(size_t)(r0 + m) * HLD + n] = g / (1.0f + exp(-g)) * u;
#endif
        }
      }
  }
#else
  for (int sp = 0; sp < nsb; sp += 2) {
    const int b = sp * 8 + lane;
    const bool has = sp + lane / 8 < nsb;
#pragma unroll
    for (int r = 0; r < GROWS; ++r) {
      const int n = min(n0 + r, F - 1);
      // the gate and up blocks decoded once, then used for every slot of the tile
      uint wg[8], wu[8];
      int gs0, gs1, us0, us1, gm0 = 0, gm1 = 0, um0 = 0, um1 = 0;
      float dg, du, gdmin = 0.0f, udmin = 0.0f;
#ifdef MOE_VB
      {
        const int sbi = has ? sp + lane / 8 : sp;
        vblock(XR(eg, n, sbi), lane % 8, kt, wg, &dg, &gdmin, &gs0, &gs1, &gm0, &gm1);
        vblock(XR(eu, n, sbi), lane % 8, kt, wu, &du, &udmin, &us0, &us1, &um0, &um1);
      }
#else
#pragma unroll
      for (int gu = 0; gu < 2; ++gu) {
        __global const uint* src = (__global const uint*)(gu ? XR(eu, n, sp) : XR(eg, n, sp));
#pragma unroll
        for (int c = 0; c < WIN_CALLS; ++c) win[c * 16 + lane] = intel_sub_group_block_read(src + c * 16);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (gu) decode32((const uchar*)win + (has ? lane / 8 : 0) * BBP, lane % 8, MOE_GRID, MOE_AUX, wu, &us0, &us1, &um0, &um1, &du, &udmin);
        else decode32((const uchar*)win + (has ? lane / 8 : 0) * BBP, lane % 8, MOE_GRID, MOE_AUX, wg, &gs0, &gs1, &gm0, &gm1, &dg, &gdmin);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      }
#endif
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < nr) {
          const int tok = stok[r0 + m];
          const uint8 a8 = has ? vload8(0, (__global const uint*)(aq + (size_t)tok * K + 32 * b)) : (uint8)0;
#ifdef ASCT  // (the scales token by token, [M][K/32]: the lanes' blocks side by side)
          const float sa = has ? asc[(size_t)tok * (K / 32) + b] : 0.0f;
#else
          const float sa = has ? asc[(size_t)b * M + tok] : 0.0f;
#endif
          ag[r][m] += sa * moe_term(a8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#ifdef Q2F
          const uint8 r8 = has ? vload8(0, (__global const uint*)(aq + Q2_AQ + (size_t)tok * K + 32 * b)) : (uint8)0;
          const float sr = has ? asc[Q2_SC + (size_t)b * M + tok] : 0.0f;
          bg[r][m] += sr * moe_term(r8, wg, dg, gdmin, gs0, gs1, gm0, gm1);
#endif
          au[r][m] += sa * moe_term(a8, wu, du, udmin, us0, us1, um0, um1);
#ifdef Q2F
          bu[r][m] += sr * moe_term(r8, wu, du, udmin, us0, us1, um0, um1);
#endif
        }
      }
    }
  }
#endif
#ifndef GU_TWO  // (GU_TWO stored h in its second pass)
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) {
#ifdef Q2F  // (the value pass's sum, then the residual's added, as the two passes stored them)
      const float g = sub_group_reduce_add(ag[r][m]) + sub_group_reduce_add(bg[r][m]);
      const float u = sub_group_reduce_add(au[r][m]) + sub_group_reduce_add(bu[r][m]);
#else
      const float g = sub_group_reduce_add(ag[r][m]), u = sub_group_reduce_add(au[r][m]);
#endif
      const int n = n0 + r;
#if defined(MOE_SITU)  // (Inkling 2: the gate-up scale on both, then situ)
      if (lane == 0 && n < F && m < nr) {
        const float es = esc_gu[e];
        h[(size_t)(r0 + m) * HLD + n] = situ_act(g * es, u * es);
      }
#elif defined(MOE_GELU)  // (Gemma 4 experts: gelu_tanh(gate) * up)
      if (lane == 0 && n < F && m < nr)
        h[(size_t)(r0 + m) * HLD + n] = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
#elif defined(SWI_CLAMP)  // (DeepSeek-V4.1: the gate clamped from above, the up both ways)
      if (lane == 0 && n < F && m < nr) {
        const float gc = fmin(g, SWI_CLAMP), uc = clamp(u, -SWI_CLAMP, SWI_CLAMP);
        h[(size_t)(r0 + m) * HLD + n] = gc / (1.0f + exp(-gc)) * uc;
      }
#else
      if (lane == 0 && n < F && m < nr) h[(size_t)(r0 + m) * HLD + n] = g / (1.0f + exp(-g)) * u;
#endif
    }
#endif
  }  // (the GU_RL row groups)
}

// y[slot][N] = weight(slot) * (h[slot] W_down_e^T); h quantized per slot (hq [slot][K], scales hsc [K/32][S]).
// TM 1 with -DFV=<columns that hold values> (Flash Next: 640 of the 768): the last superblock's REM value blocks
// of the sub-group's GROWS rows are spread over the lanes (lane = row * REM + block) instead of each row taking a
// whole step with 16 - REM lanes on padding or past the row; each lane's term goes back to the lane that held it
// before (sub_group_shuffle) and is added there in the same order: bit-identical, as the skipped blocks' terms are
// exactly zero (their activations quantize to 0 with scale 0).
// -DDN_QIN (one token, 2026-12-10): hq is the slot's f32 h (moe_gateup_q's output, rows of K) and each lane quantizes
// the 32-value block it reads in a step, moe.cl moe_quant's steps (the amax of the 32 values, the same products and
// roundings), so moe_quant's launch goes: the same int8 values and scales, bit for bit. Not with -DFV (its packed tail).
// With -DQ2F (two passes, the plan's qin, plan-b60-generation step 2a, 2026-12-11) the residual's block too, as
// moe_quant's -DQ2M steps: v - rte(v * inv) * (amax / 127), its own amax, scale and roundings
// Since 2026-12-11 also on the staged-window path of one token (TM 1, the types without a vector decoder: Q4_K / Q5_K
// / Q2_K / Q3_K / the codebook types): each step's 32-value block quantized once for the sub-group's rows, the same
// bytes and scales as moe_quant's. GU_TWO (bit for bit with the plain loop, a TM > 1 form) is not taken with it
#ifdef DN_QIN
#if TM != 1 || defined(FV)
#error "DN_QIN: one token (TM 1) without FV only"
#endif
#ifdef GU_TWO
#undef GU_TWO
#endif
#ifdef Q2F
inline void dn_q32(__global const float* p, uint8* a, float* sa, uint8* a2, float* sa2) {
#else
inline void dn_q32(__global const float* p, uint8* a, float* sa) {
#endif
  float v[32];
  const float16 x0 = vload16(0, p), x1 = vload16(1, p);
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = x0[i], v[16 + i] = x1[i];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmax(amax, fabs(v[i]));
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  uint q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; ++i) q[i / 4] |= (uint)(convert_int_rte(v[i] * inv) & 0xFF) << (8 * (i % 4));
  *a = (uint8)(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
  *sa = amax / 127.0f;
#ifdef Q2F
  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] -= (float)convert_int_rte(v[i] * inv) * (amax / 127.0f);
    rmax = fmax(rmax, fabs(v[i]));
  }
  const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
  uint r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; ++i) r[i / 4] |= (uint)(convert_int_rte(v[i] * rinv) & 0xFF) << (8 * (i % 4));
  *a2 = (uint8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
  *sa2 = rmax / 127.0f;
#endif
}
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_down_q(__global const uchar* rd, int N, int K, __global const uint* tabs, __global const char* hq,
                         __global const float* hsc, int S, __global const int* tiles, __global const float* swt,
                         __global float* y XARGS_D) {
  __local uint win_all[16][WIN_CALLS * 16];
  // (win_all holds 16 sub-groups' windows: the launches use work-groups of 256 or 64. A larger group would share
  //  windows, a silent race: it returns instead. Audit 2026-11-12 #7; uniform over the group, before any barrier)
  if (get_num_sub_groups() > 16) return;
  __local uint* win = win_all[get_sub_group_id() & 15];
  MOE_LGRID
  MOE_LAUX
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
#ifdef MOE_VB
  __local uint kt[VB_TABLES];
  vb_tables(kt, tabs);
#else
  moe_stage(lgrid, laux, tabs);
#endif
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int lane = get_sub_group_local_id(), nsb = K / 256;
  __global const uchar* ed = XBASE(rd, xod, e, N);
  // (-DDN_RL=R, one token: as moe_gateup_q's GU_RL, R groups of GROWS rows a sub-group in turn, the decode tables
  //  staged once for them; each row's terms, order and store as before: bit-identical)
#if defined(DN_RL) && DN_RL > 1
  for (int rl = 0; rl < DN_RL; ++rl) {
    const int n0 = ((int)(get_global_id(0) / 16) * DN_RL + rl) * GROWS;
    if (n0 >= N) break;  // (uniform over the sub-group)
#else
  {
    const int n0 = (get_global_id(0) / 16) * GROWS;
#endif
  float acc[GROWS][TM];
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
#ifdef Q2F  // (two-pass mode: h's residual at -DQ2M bytes / -DQ2MS floats, as moe_quant writes it)
  float acc2[GROWS][TM];
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) acc2[r][m] = 0.0f;
#endif
#ifdef MOE_T1
  {
    const int hs = lane / 8, ib = lane % 8;
#ifdef DN_QIN
    __global const float* hr = (__global const float*)hq + (size_t)r0 * K;
#else
    __global const uint* ap = (__global const uint*)(hq + (size_t)r0 * K);
    __global const float* sap = hsc + r0;
#ifdef Q2F
    __global const uint* ap2 = (__global const uint*)(hq + Q2M + (size_t)r0 * K);
    __global const float* sap2 = hsc + Q2MS + r0;
#endif
#endif
    __global const uchar* pr[GROWS];
#pragma unroll
    for (int r = 0; r < GROWS; ++r) pr[r] = XR(ed, min(n0 + r, N - 1), 0);
#if defined(FV) && DN_PACK
#define DN_FULL (2 * ((FV) / 512))            // superblocks in whole value pairs
#define DN_REM ((FV) / 32 - 8 * DN_FULL)       // value blocks after them
    const int spe = DN_FULL;
#else
    const int spe = nsb;
#endif
    for (int sp = 0; sp < spe; sp += 2) {
      const bool has = sp + hs < nsb;
      const int sbi = has ? sp + hs : sp, bc = sbi * 8 + ib;
#ifdef DN_QIN
      uint8 a8;
      float sa;
#ifdef Q2F
      uint8 r8;
      float sr;
      dn_q32(hr + 32 * bc, &a8, &sa, &r8, &sr);
      r8 = has ? r8 : (uint8)0;
      sr = has ? sr : 0.0f;
#else
      dn_q32(hr + 32 * bc, &a8, &sa);
#endif
      a8 = has ? a8 : (uint8)0;
      sa = has ? sa : 0.0f;
#else
      uint8 a8 = vload8(0, ap + 8 * bc);
      float sa = sap[(size_t)bc * S];
      a8 = has ? a8 : (uint8)0;
      sa = has ? sa : 0.0f;
#ifdef Q2F
      uint8 r8 = vload8(0, ap2 + 8 * bc);
      float sr = sap2[(size_t)bc * S];
      r8 = has ? r8 : (uint8)0;
      sr = has ? sr : 0.0f;
#endif
#endif
#pragma unroll
      for (int r = 0; r < GROWS; ++r) {
        uint w[8];
        int sc0, sc1, mn0 = 0, mn1 = 0;
        float d, dmin = 0.0f;
        vblock(pr[r] + sbi * BBP, ib, kt, w, &d, &dmin, &sc0, &sc1, &mn0, &mn1);
        acc[r][0] += sa * moe_term(a8, w, d, dmin, sc0, sc1, mn0, mn1);
#ifdef Q2F
        acc2[r][0] += sr * moe_term(r8, w, d, dmin, sc0, sc1, mn0, mn1);
#endif
      }
    }
#if defined(FV) && DN_PACK
#if DN_REM > 0 && DN_REM <= 8 && DN_REM * GROWS <= 16
    {
      const int rr = min(lane / DN_REM, GROWS - 1), j = lane % DN_REM, bc = 8 * DN_FULL + j;
      const uint8 a8 = vload8(0, ap + 8 * bc);
      const float sa = sap[(size_t)bc * S], st = lane < DN_REM ? sa : 0.0f;
      uint w[8];
      int sc0, sc1, mn0 = 0, mn1 = 0;
      float d, dmin = 0.0f;
      vblock(XR(ed, min(n0 + rr, N - 1), DN_FULL), j, kt, w, &d, &dmin, &sc0, &sc1, &mn0, &mn1);
      const float t = moe_term(a8, w, d, dmin, sc0, sc1, mn0, mn1);
#pragma unroll
      for (int r = 0; r < GROWS; ++r) acc[r][0] += st * intel_sub_group_shuffle(t, r * DN_REM + j);
#ifdef Q2F
      const uint8 r8 = vload8(0, ap2 + 8 * bc);
      const float sr = sap2[(size_t)bc * S], st2 = lane < DN_REM ? sr : 0.0f;
      const float t2 = moe_term(r8, w, d, dmin, sc0, sc1, mn0, mn1);
#pragma unroll
      for (int r = 0; r < GROWS; ++r) acc2[r][0] += st2 * intel_sub_group_shuffle(t2, r * DN_REM + j);
#endif
    }
#elif DN_REM > 0
    {
      const int sp = DN_FULL;
      const bool has = sp + hs < nsb;
      const int sbi = has ? sp + hs : sp, bc = sbi * 8 + ib;
      uint8 a8 = vload8(0, ap + 8 * bc);
      float sa = sap[(size_t)bc * S];
      a8 = has ? a8 : (uint8)0;
      sa = has ? sa : 0.0f;
#ifdef Q2F
      uint8 r8 = vload8(0, ap2 + 8 * bc);
      float sr = sap2[(size_t)bc * S];
      r8 = has ? r8 : (uint8)0;
      sr = has ? sr : 0.0f;
#endif
#pragma unroll
      for (int r = 0; r < GROWS; ++r) {
        uint w[8];
        int sc0, sc1, mn0 = 0, mn1 = 0;
        float d, dmin = 0.0f;
        vblock(pr[r] + sbi * BBP, ib, kt, w, &d, &dmin, &sc0, &sc1, &mn0, &mn1);
        acc[r][0] += sa * moe_term(a8, w, d, dmin, sc0, sc1, mn0, mn1);
#ifdef Q2F
        acc2[r][0] += sr * moe_term(r8, w, d, dmin, sc0, sc1, mn0, mn1);
#endif
      }
    }
#endif
#endif
  }
#elif defined(GU_TWO)
  // (GU_TWO, as moe_gateup_q: the tile's slots in chunks of GU_MC, the blocks decoded again for each chunk; Q5_K at
  //  TM 16 spilled 78 scratch messages on mtl in one pass, ocloc 26.40; same terms in the same order: bit-identical)
#pragma unroll 1
  for (int m0 = 0; m0 < TM; m0 += GU_MC) {
    if (m0 >= nr) break;  // (uniform)
    float ac[GROWS][GU_MC];
#pragma unroll
    for (int r = 0; r < GROWS; ++r)
#pragma unroll
      for (int j = 0; j < GU_MC; ++j) ac[r][j] = 0.0f;
    for (int sp = 0; sp < nsb; sp += 2) {
      const int b = sp * 8 + lane;
      const bool has = sp + lane / 8 < nsb;
#pragma unroll
      for (int r = 0; r < GROWS; ++r) {
        const int n = min(n0 + r, N - 1);
        uint w[8];
        int sc0, sc1, mn0 = 0, mn1 = 0;
        float d, dmin = 0.0f;
#ifdef MOE_VB
        vblock(XR(ed, n, (has ? sp + lane / 8 : sp)), lane % 8, kt, w, &d, &dmin, &sc0, &sc1, &mn0, &mn1);
#else
        __global const uint* src = (__global const uint*)XR(ed, n, sp);
#pragma unroll
        for (int c = 0; c < WIN_CALLS; ++c) win[c * 16 + lane] = intel_sub_group_block_read(src + c * 16);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        decode32((const uchar*)win + (has ? lane / 8 : 0) * BBP, lane % 8, MOE_GRID, MOE_AUX, w, &sc0, &sc1, &mn0, &mn1, &d, &dmin);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#endif
#pragma unroll
        for (int j = 0; j < GU_MC; ++j) {
          const int m = m0 + j;
          if (m < nr) {
            const int row = r0 + m;
            const uint8 a8 = has ? vload8(0, (__global const uint*)(hq + (size_t)row * K + 32 * b)) : (uint8)0;
            const float sa = has ? hsc[(size_t)b * S + row] : 0.0f;
            ac[r][j] += sa * moe_term(a8, w, d, dmin, sc0, sc1, mn0, mn1);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < GROWS; ++r)
#pragma unroll
      for (int j = 0; j < GU_MC; ++j) {
        const int m = m0 + j;
        const float v = sub_group_reduce_add(ac[r][j]);
        const int n = n0 + r;
        if (lane == 0 && n < N && m < nr) y[(size_t)(r0 + m) * N + n] = swt[r0 + m] * v;
      }
  }
#else
  for (int sp = 0; sp < nsb; sp += 2) {
    const int b = sp * 8 + lane;
    const bool has = sp + lane / 8 < nsb;
#ifdef DN_QIN  // (TM 1: the slot's block b quantized once a step, for every row below)
    uint8 qa8;
    float qsa;
    __global const float* qh = (__global const float*)hq + (size_t)r0 * K + 32 * (has ? b : 0);
#ifdef Q2F
    uint8 qr8;
    float qsr;
    dn_q32(qh, &qa8, &qsa, &qr8, &qsr);
#else
    dn_q32(qh, &qa8, &qsa);
#endif
#endif
#pragma unroll
    for (int r = 0; r < GROWS; ++r) {
      const int n = min(n0 + r, N - 1);
      uint w[8];
      int sc0, sc1, mn0 = 0, mn1 = 0;
      float d, dmin = 0.0f;
#ifdef MOE_VB
      vblock(XR(ed, n, (has ? sp + lane / 8 : sp)), lane % 8, kt, w, &d, &dmin, &sc0, &sc1,
             &mn0, &mn1);
#else
      __global const uint* src = (__global const uint*)XR(ed, n, sp);
#pragma unroll
      for (int c = 0; c < WIN_CALLS; ++c) win[c * 16 + lane] = intel_sub_group_block_read(src + c * 16);
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      decode32((const uchar*)win + (has ? lane / 8 : 0) * BBP, lane % 8, MOE_GRID, MOE_AUX, w, &sc0, &sc1, &mn0, &mn1, &d, &dmin);
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#endif
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < nr) {
#ifdef DN_QIN
          const uint8 a8 = has ? qa8 : (uint8)0;
          const float sa = has ? qsa : 0.0f;
#else
          const int row = r0 + m;
          const uint8 a8 = has ? vload8(0, (__global const uint*)(hq + (size_t)row * K + 32 * b)) : (uint8)0;
          const float sa = has ? hsc[(size_t)b * S + row] : 0.0f;
#endif
          acc[r][m] += sa * moe_term(a8, w, d, dmin, sc0, sc1, mn0, mn1);
#ifdef Q2F
#ifdef DN_QIN
          const uint8 r8 = has ? qr8 : (uint8)0;
          const float sr = has ? qsr : 0.0f;
#else
          const uint8 r8 = has ? vload8(0, (__global const uint*)(hq + Q2M + (size_t)row * K + 32 * b)) : (uint8)0;
          const float sr = has ? hsc[Q2MS + (size_t)b * S + row] : 0.0f;
#endif
          acc2[r][m] += sr * moe_term(r8, w, d, dmin, sc0, sc1, mn0, mn1);
#endif
        }
      }
    }
  }
#endif
#ifndef GU_TWO  // (GU_TWO stored y chunk by chunk)
#pragma unroll
  for (int r = 0; r < GROWS; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float v = sub_group_reduce_add(acc[r][m]);
      const int n = n0 + r;
#ifdef Q2F  // (as the two passes: the weighted value sum, then the weighted residual sum added)
      const float v2 = sub_group_reduce_add(acc2[r][m]);
      if (lane == 0 && n < N && m < nr) y[(size_t)(r0 + m) * N + n] = swt[r0 + m] * v + swt[r0 + m] * v2;
#else
      if (lane == 0 && n < N && m < nr) y[(size_t)(r0 + m) * N + n] = swt[r0 + m] * v;
#endif
    }
#endif
  }  // (the DN_RL row groups)
}

#endif  // MOE_Q

// ---- Mixture-of-experts prompt chunks straight from the raw expert rows (-DMOE_RG): the per-tile int8 GEMM of
// kernels/gemm.cl (-DMOE_TILES, W8 layouts 101 = per-32 and 100 = per-16 scales) with each lane decoding its own
// weight row's superblocks in registers instead of reading decode_w8's copy. The same int8 weights and scales and the
// same order of operations, so the results are those of decode_w8 + gemm, bit for bit, without the decode pass and
// its writes. Lanes = 16 rows of one expert; a tile's tokens are broadcast as in the GEMM. Types without per-block
// mins that decode_w8 does not requantize (not Q2_K / Q4_K / Q5_K; Q4_K / Q5_K with their mins under ARC_MOE_RG_KQ=1,
// RG_MIN below, not decode_w8 + gemm's results then). The per-32 float types (Q8_0, Q4_0, IQ4_NL,
// Q2_0) as the GEMM's native Q8_0 form: the block scale times the activation scale per 32-block.
// C[r][gc * 16 + lane] for the tiles tstart[0] .. tstart[ne] (moe_scan), looped with the launch's y size as stride;
// accumulate: 0 store, 1 add, 2 C = silu(C) * result; kv: the columns that hold values (K, or less for rows padded to
// whole superblocks). grid (N, ny), local (16, 1).
#ifdef MOE_RG
#define RG_SC32 (QT == IQ4_XS || QT == IQ3_S || QT == IQ3_XXS || QT == IQ2_XXS || PER32)
// (Q4_K / Q5_K, ARC_MOE_RG_KQ=1, 2026-12-07: one scale and one min per 32 values, d and dmin per superblock; the DP4a
//  form of RG_SC32 with each block's term as the per-tile kernels' moe_term, d x (scale x dot) - dmin x (min x
//  activation sum), times the block's activation scale straight into the sum (as PER32), each 32-block read with
//  vblock (RG_VB below) instead of the superblock's copy: ocloc 26.40 0 scratch messages on mtl-h, arl-h, lnl-m,
//  dg2-g10, bmg-g21, ptl-h, with and without XCACHE (the copy spilled 8-75 on mtl / arl / dg2 / ptl, with or without
//  per-superblock sums); the activation sums from the int8 rows themselves.
//  On XMX too since 2026-12-08 (16 lanes: the mins' activation sums as a DPAS against ones). Not the per-tile kernels' order of sums: KL-checked, not bit for bit)
#define RG_MIN (QT == Q4_K || QT == Q5_K)
#ifndef RG_TP
#define RG_TP 4  // tokens per step (no spills with 256 registers for IQ3_XXS / IQ4_XS / Q3_K; 8 or 16 spill)
#endif
// -DRG_TM=32 / 64 (item 7 step 1, 2026-12-08; the 16-lane XMX form only): a tile of 32 / 64 slots, each weight row's
// superblocks decoded once for all of them instead of once per 16 (the tiles built at that size, moe_scan). Lane l
// holds slots l, l + 16, ... (RG_TK of them); each slot's steps are the 16-slot tile's, in its order: bit for bit
#ifndef RG_TM
#define RG_TM 16
#endif
#define RG_TK (RG_TM / 16)
#if RG_TM != 16 && (RG_TM != 32 && RG_TM != 64 || !defined(RG_XMX) || defined(RG_SG8))
#error "RG_TM: 16, or 32 / 64 with -DRG_XMX on 16 lanes"
#endif
// (slot m's value of a per-slot quantity x[RG_TK] held by lane m % 16 in x[m / 16]; m a constant after unrolling.
//  A 16-slot tile: x a scalar at lane m, main's code unchanged (the same ISA), m may be a run-time value there
//  (RG_TH=8's halves))
#if RG_TK == 1
#define RG_S(x, m) RG_B((x), (m))
#else
#define RG_S(x, m) RG_B((x)[(m) / 16], (m) % 16)
#endif
#ifndef RG_TH
#define RG_TH RG_TM  // (slots a half-pass of the tile: 16, one pass; 8 with ARC_MOE_RG_TH=8, zero/gemm/kind_defaults.h moe_rg_th)
#endif
#if RG_TK > 1 && RG_TH != RG_TM
#error "RG_TM 32 / 64: the whole tile in one pass (RG_TH = RG_TM)"
#endif
// -DRG_Q2A=<bytes> -DRG_Q2S=<floats> (2026-12-08, zero/gemm/strategies/expert.h moe_rg): a two-pass model's (Qwen4's)
// values and their residual in one launch, the residual's int8 rows RG_Q2A bytes after aq and its scales RG_Q2S floats
// after asc. Each block's weights are decoded once for both; each pass keeps its own sums in the order of its own launch,
// and the store adds them as the two launches did: the same results bit for bit, half the launches and decodes
#ifdef RG_Q2A
#define RG_NP 2
#else
#define RG_NP 1
#define RG_Q2A 0
#define RG_Q2S 0
#endif
#ifndef RG_Q2B
#define RG_Q2B 0
#endif
#define RG_B(x, i) intel_sub_group_shuffle((x), (i))
// (Q4_0 / Q8_0: each 32-block read straight from global memory with vblock, gemv_v's decoder, instead of copying the
// whole superblock into registers first: that copy (36 / 68 words per lane) made moe_rg spill 2.6 KB per thread on
// Gemma 4's Q4_0 experts. The same bytes and the same weights: bit-identical. -DRG_COPY: the copy, for A/B)
// (IQ4_XS in the 32 / 64-slot tiles too: its superblock copy (34 words a lane) beside 32 / 64 slots' sums spilled)
// (-DRG_SLM_KQ, Spec 0003: opt-in coalesced lsbu[16][BBP/4] SLM staging; default OFF on bmg-g21 where direct vblock
//  RG_VB=1 outperformed SLM staging by +15.8% in exp-001 and gave Q4_0 -142ms in exp-015; Q5_0X & Q6_0 also take RG_VB)
#if (((QT == Q4_0 || QT == Q5_0X || QT == Q6_0) && !defined(RG_SLM_KQ)) || QT == Q8_0 || (RG_MIN && !defined(RG_SLM_KQ)) || (RG_TK > 1 && QT == IQ4_XS)) && !defined(RG_COPY)
#define RG_VB 1
#endif
#ifdef XCACHE
#define XARGS_RG , __global const ulong* xaddr, int xoff
#else
#define XARGS_RG
#endif
#ifdef RG_ABSUM
#define ABSUM_ARG , __global const short* restrict absum
#else
#define ABSUM_ARG
#endif
// -DRG_XMX (the plan's X1, 2026-11-17; zero/xe2/engine_moe_xw.h): the types with one scale per 32 values (RG_SC32:
// IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS and the per-32 float types) take each 64-value chunk's dot products as int8 DPAS
// instead of DP4a. A lane's 32 decoded values (lo / hi, 8 words of 4) are DPAS's B operand as they are (lane = column);
// the A operand is 8 of the tile's tokens, lane l holding their values 2l and 2l + 1 (one ushort block read per row).
// A DPAS gives the 32-value integer sums exactly, as the DP4a loop does, and the float epilogue is the same fma's in the
// same order: bit for bit the DP4a kernel's results (checked once per type at the first use, engine_moe_xw.h).
// -DRG_XEMU: DPAS emulated with DP4a (tests on a GPU without XMX).
// -DRG_SG8 (with -DRG_XMX, 2026-11-24; zero/xe2/engine_moe_xw.h): the same kernel for GPUs whose DPAS takes 8-lane
// sub-groups (Alchemist, the 140T): lanes = 8 weight rows (a 16-row group is two sub-groups, as gemm_x8's halves), each
// lane holding two of the tile's 16 slots (l and l + 8; rows past the tile repeat its last slot). A lane's 32 decoded
// values are the B operand as on 16 lanes; the A operand is 8 tokens, lane l holding their values 4l .. 4l + 3 (one
// uint block read per row). The integer sums and the float steps per token are the 16-lane kernel's, in its order: the
// DP4a moe_rg's results bit for bit (checked at the first use). The types with one scale per 32 values only.
// -DRG_XEMU: the 8-lane DPAS emulated with DP4a, as gemm_x8.cl's X8_EMU.
#ifdef RG_SG8
#if !defined(RG_XMX) || !RG_SC32
#error "RG_SG8: -DRG_XMX and a type with one scale per 32 values"
#endif
#if RG_NP > 1
#error "RG_SG8: one pass a launch (no -DRG_Q2A)"
#endif
#define RG_SGN 8
#ifdef RG_XEMU
#ifdef RG_XBAD  // (ARC_MOE_RG_XEMU=2: a wrong DPAS, no broadcast, which the first-use check must refuse)
#define RG8A(a, w) (a)
#else
#define RG8A(a, w) intel_sub_group_shuffle((a), (w))
#endif
inline int rg8_row(uint a, int8 b) {
  int acc = 0;
  acc += dot_4x8packed_ss_int(RG8A(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(RG8A(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(RG8A(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(RG8A(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(RG8A(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(RG8A(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(RG8A(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(RG8A(a, 7), (uint)b.s7);
  return acc;
}
inline int8 rg8_mad(int8 a, int8 b) {
  return (int8)(rg8_row((uint)a.s0, b), rg8_row((uint)a.s1, b), rg8_row((uint)a.s2, b), rg8_row((uint)a.s3, b),
                rg8_row((uint)a.s4, b), rg8_row((uint)a.s5, b), rg8_row((uint)a.s6, b), rg8_row((uint)a.s7, b));
}
#else
#define rg8_mad(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (int8)(0))
#endif
// -DRG_DPASW (ARC_MOE_DPASW=1, 2026-11-24, discrete 8-lane cards: Alchemist): the split DPAS on a fused EU pair
// (cl_intel_subgroup_split_matrix_multiply_accumulate, dpasw), as gemm_xw8.cl's XS_DPASW. A work-group's two sub-groups
// (hg 0 and 1: the same tile and tokens, the two halves of a 16-row group) each read half of the token operand (rows
// 0-3 / 4-7) and the hardware exchanges the halves: each still gets its 8 x 8 sums. Every DPAS is reached by both (the
// loops' bounds are the work-group's). The pairing is the driver's: the first-use check compares it with DP4a bit for
// bit. Under RG_XEMU the whole operand is read and the plain DPAS emulated
#if defined(RG_DPASW) && !defined(RG_XEMU)
#pragma OPENCL EXTENSION cl_intel_subgroup_split_matrix_multiply_accumulate : enable
#define RG8_SPLIT 1
#endif
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void moe_rg(__global const uchar* raw, int N, int K, __global const uint* tabs, __global const char* restrict aq,
                     __global const float* restrict asc, __global float* restrict C, int M, int ldc, int accumulate,
                     __global const int* restrict tiles, __global const int* restrict tstart, int ne,
                     __global const int* restrict rowmap, int use_map, __global const float* restrict rowscale,
                     int use_scale, int kv XARGS_RG SITU_ARG) {
  const int gy = get_group_id(1), ngy = get_num_groups(1);
  if (tstart[0] + gy >= tstart[ne]) return;  // (no tile for this work-group: before the staging)
#ifdef GRID_OFF
  __local uint lgrid[GRID_N];
  for (int i = get_local_id(0); i < GRID_N; i += get_local_size(0)) lgrid[i] = tabs[GRID_OFF + i];
  const uint* grid = lgrid;
#else
  const uint* grid = tabs;
#endif
#ifdef AUX_OFF
  __local uint laux[AUX_N];
  for (int i = get_local_id(0); i < AUX_N; i += get_local_size(0)) laux[i] = tabs[AUX_OFF + i];
  const uint* aux = laux;
#else
  const uint* aux = tabs;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#ifdef RG_VB
  __local uint kt[VB_TABLES];  // (unused by these types)
#endif
  const int lane = get_sub_group_local_id(), gc = get_group_id(0), nsb = K / 256, t_end = tstart[ne];
  const int hg = ((int)get_local_id(0) / RG_SGN) & 1;  // (which half of the 16-row group)
  for (int t = tstart[0] + gy; t < t_end; t += ngy) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
    int rl[2], tokl[2];  // (slots lane and lane + 8)
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      rl[v] = r0 + min(lane + RG_SGN * v, nr - 1);
      tokl[v] = use_map ? rowmap[rl[v]] : rl[v];
    }
    const int n = gc * 16 + hg * RG_SGN + lane;  // this lane's weight row
#ifdef XCACHE
    __global const uchar* wrow = (__global const uchar*)xaddr[e] + xoff + (size_t)n * nsb * BBP;
#else
    __global const uchar* wrow = raw + ((size_t)e * N + n) * nsb * BBP;
#endif
    float res[RG_TM];
#pragma unroll
    for (int m = 0; m < RG_TM; ++m) res[m] = 0.0f;
    for (int s = 0; s < nsb; ++s) {
#ifdef RG_VB
      __global const uchar* sbp = wrow + (size_t)s * BBP;
#elif !defined(RG_SG8)
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int rr = gc * 16 + r < N ? r : 0;
        __global const uint* rsrc = (__global const uint*)(ebase + (size_t)rr * nsb * BBP + (size_t)s * BBP);
#pragma unroll
        for (int i = lane; i < BBP / 4; i += 16) lsbu[r][i] = rsrc[i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uchar* p = (const uchar*)lsbu[lane];
#else
      uint sbu[BBP / 4];
      {
        __global const uint* src = (__global const uint*)(wrow + (size_t)s * BBP);
#pragma unroll
        for (int i = 0; i < BBP / 8; ++i) {
          const uint2 v = vload2(i, src);
          sbu[2 * i] = v.x;
          sbu[2 * i + 1] = v.y;
        }
      }
      const uchar* p = (const uchar*)sbu;
#endif
      float tq[RG_TM];
#pragma unroll
      for (int m = 0; m < RG_TM; ++m) tq[m] = 0.0f;
      float d = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (s * 256 + 64 * j >= kv) break;  // (columns past kv: padding; kv % 64 == 0)
        uint lo[8], hi[8];
        int a0, a1, b0, b1, mn0, mn1;
        float dl, dmin;
#ifdef RG_VB
        vblock(sbp, 2 * j, kt, lo, &dl, &dmin, &a0, &a1, &mn0, &mn1);
        vblock(sbp, 2 * j + 1, kt, hi, &d, &dmin, &b0, &b1, &mn0, &mn1);
#else
        decode32(p, 2 * j, grid, aux, lo, &a0, &a1, &mn0, &mn1, &dl, &dmin);
        decode32(p, 2 * j + 1, grid, aux, hi, &b0, &b1, &mn0, &mn1, &d, &dmin);
#endif
        a0 = (int)(char)a0; a1 = (int)(char)a1; b0 = (int)(char)b0; b1 = (int)(char)b1;
        float avl[2], avh[2];  // (slots lane and lane + 8)
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          avl[v] = asc[((size_t)s * 8 + 2 * j) * M + tokl[v]];
          avh[v] = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl[v]];
        }
        const int8 blo = as_int8((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]));
        const int8 bhi = as_int8((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]));
#pragma unroll
        for (int tg = 0; tg < 2; ++tg) {  // (slots tg * 8 .. tg * 8 + 7: lane r's slot tg)
#ifdef RG8_SPLIT
          int al[4], ah[4];  // (this sub-group's half of the 8 token rows: hg 0 rows 0-3, hg 1 rows 4-7)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            __global const uint* ap = (__global const uint*)(aq + (size_t)RG_B(tokl[tg], hg * 4 + r) * K + s * 256 + j * 64);
            al[r] = as_int(intel_sub_group_block_read(ap));
            ah[r] = as_int(intel_sub_group_block_read(ap + 8));
          }
          const int8 x0 = intel_sub_group_i8_i8_split_matrix_mad_k32((int4)(al[0], al[1], al[2], al[3]), blo, (int8)(0));
          const int8 x1 = intel_sub_group_i8_i8_split_matrix_mad_k32((int4)(ah[0], ah[1], ah[2], ah[3]), bhi, (int8)(0));
#else
          int al[8], ah[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            __global const uint* ap = (__global const uint*)(aq + (size_t)RG_B(tokl[tg], r) * K + s * 256 + j * 64);
            al[r] = as_int(intel_sub_group_block_read(ap));      // values 0 .. 31 of the chunk
            ah[r] = as_int(intel_sub_group_block_read(ap + 8));  // values 32 .. 63
          }
          const int8 x0 = rg8_mad((int8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]), blo);
          const int8 x1 = rg8_mad((int8)(ah[0], ah[1], ah[2], ah[3], ah[4], ah[5], ah[6], ah[7]), bhi);
#endif
          const int cv0[8] = {x0.s0, x0.s1, x0.s2, x0.s3, x0.s4, x0.s5, x0.s6, x0.s7};
          const int cv1[8] = {x1.s0, x1.s1, x1.s2, x1.s3, x1.s4, x1.s5, x1.s6, x1.s7};
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int m = tg * 8 + r;
#if PER32
            res[m] = fma(RG_B(avl[tg], r) * dl, (float)cv0[r], fma(RG_B(avh[tg], r) * d, (float)cv1[r], res[m]));
#else
            const float plo = (float)cv0[r] * (float)a0, phi = (float)cv1[r] * (float)b0;
            tq[m] = fma(RG_B(avl[tg], r), plo, fma(RG_B(avh[tg], r), phi, tq[m]));
#endif
          }
        }
      }
#if !PER32
#pragma unroll
      for (int m = 0; m < RG_TM; ++m) res[m] = fma(d, tq[m], res[m]);
#endif
    }
    float rsc[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) rsc[v] = use_scale ? rowscale[rl[v]] : 1.0f;
#pragma unroll
    for (int m = 0; m < RG_TM; ++m) {
      if (m >= nr) break;
      __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + gc * 16 + hg * RG_SGN);
      float v = res[m] * RG_B(rsc[m / 8], m % 8);
      if (accumulate == 1) {
        v += as_float(intel_sub_group_block_read(cp));
      } else if (accumulate == 2) {
        const float g = as_float(intel_sub_group_block_read(cp));
#ifdef MOE_SITU  // (Inkling 2: the gate pass stored the gate unscaled; the gate-up scale on both, then situ)
        const float es = esc_gu[e];
        v = situ_act(g * es, v * es);
#else
        v *= g / (1.0f + exp(-g));
#endif
      }
      intel_sub_group_block_write(cp, as_uint(v));
    }
  }
}
#else  // !RG_SG8: the 16-lane kernel
#if defined(RG_XMX) && defined(RG_XEMU)
inline int8 rg_mad(short8 a, int8 b) {
  const int av[8] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7};
  const uint bw[8] = {(uint)b.s0, (uint)b.s1, (uint)b.s2, (uint)b.s3, (uint)b.s4, (uint)b.s5, (uint)b.s6, (uint)b.s7};
  int cr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int w = 0; w < 8; ++w)
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      // (values 4w .. 4w + 3 of row r: lanes 2w and 2w + 1, two bytes each)
      const uint lo = (uint)intel_sub_group_shuffle(av[r], 2 * w) & 0xFFFFu;
      const uint hi = (uint)intel_sub_group_shuffle(av[r], 2 * w + 1) & 0xFFFFu;
      cr[r] += dot_4x8packed_ss_int(lo | (hi << 16), bw[w]);
    }
  return (int8)(cr[0], cr[1], cr[2], cr[3], cr[4], cr[5], cr[6], cr[7]);
}
#elif defined(RG_XMX)
#define rg_mad(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (int8)(0))
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_rg(__global const uchar* raw, int N, int K, __global const uint* tabs, __global const char* restrict aq,
                     __global const float* restrict asc, __global float* restrict C, int M, int ldc, int accumulate,
                     __global const int* restrict tiles, __global const int* restrict tstart, int ne,
                     __global const int* restrict rowmap, int use_map, __global const float* restrict rowscale,
                     int use_scale, int kv XARGS_RG ABSUM_ARG SITU_ARG) {
  const int gy = get_group_id(1), ngy = get_num_groups(1);
  if (tstart[0] + gy >= tstart[ne]) return;  // (no tile for this work-group: before the staging)
#ifdef GRID_OFF
  __local uint lgrid[GRID_N];
  for (int i = get_local_id(0); i < GRID_N; i += get_local_size(0)) lgrid[i] = tabs[GRID_OFF + i];
  const uint* grid = lgrid;
#else
  const uint* grid = tabs;
#endif
#ifdef AUX_OFF
  __local uint laux[AUX_N];
  for (int i = get_local_id(0); i < AUX_N; i += get_local_size(0)) laux[i] = tabs[AUX_OFF + i];
  const uint* aux = laux;
#else
  const uint* aux = tabs;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#ifdef RG_VB
  __local uint kt[VB_TABLES];  // (IQ4_XS's value tables, pre-shifted as vb_tables makes them, for a 16-item work-group)
#if QT == IQ4_XS
  for (int i = get_local_id(0); i < 64; i += get_local_size(0))
    kt[i] = ((tabs[VB_TAB + (i % 16) / 4] >> (8 * ((i % 16) % 4))) & 0xFFu) << (8 * (i / 16));
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
#elif !defined(RG_SG8)
  __local uint lsbu[16][BBP / 4];  // coalesced 16-row super-block staging (lws = {16, 1})
#endif
  const int lane = get_sub_group_local_id(), gc = get_group_id(0), nsb = K / 256, t_end = tstart[ne];
  for (int t = tstart[0] + gy; t < t_end; t += ngy) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
#if RG_TK == 1
    const int rl = r0 + min(lane, nr - 1);  // this lane's slot (rows past the tile repeat its last slot)
    const int tokl = use_map ? rowmap[rl] : rl;
#else
    int rl[RG_TK], tokl[RG_TK];  // this lane's slots l, l + 16, ... (rows past the tile repeat its last slot)
#pragma unroll
    for (int k = 0; k < RG_TK; ++k) rl[k] = r0 + min(16 * k + lane, nr - 1), tokl[k] = use_map ? rowmap[rl[k]] : rl[k];
#endif
    const int n = gc * 16 + lane;  // this lane's weight row
#ifdef XCACHE
    __global const uchar* ebase = (__global const uchar*)xaddr[e] + xoff + (size_t)(gc * 16) * nsb * BBP;
    __global const uchar* wrow = ebase + (size_t)lane * nsb * BBP;
#else
    __global const uchar* ebase = raw + ((size_t)e * N + (size_t)(gc * 16)) * nsb * BBP;
    __global const uchar* wrow = ebase + (size_t)lane * nsb * BBP;
#endif
    // (-DRG_TH=8: the tile's 16 slots in two halves of 8, each over the whole row: half the sums live, the weights
    //  decoded twice; each slot's steps in the same order, so the same results bit for bit)
#pragma unroll 1
    for (int h0 = 0; h0 < RG_TM; h0 += RG_TH) {
    if (h0 >= nr) break;  // (a tile of 8 slots or fewer: one half)
    float res[RG_NP][RG_TH];
#pragma unroll
    for (int ps = 0; ps < RG_NP; ++ps)
#pragma unroll
      for (int m = 0; m < RG_TH; ++m) res[ps][m] = 0.0f;
    for (int s = 0; s < nsb; ++s) {
#ifdef RG_VB
      __global const uchar* sbp = wrow + (size_t)s * BBP;
#elif !defined(RG_SG8)
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int rr = gc * 16 + r < N ? r : 0;
        __global const uint* rsrc = (__global const uint*)(ebase + (size_t)rr * nsb * BBP + (size_t)s * BBP);
#pragma unroll
        for (int i = lane; i < BBP / 4; i += 16) lsbu[r][i] = rsrc[i];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      const uchar* p = (const uchar*)lsbu[lane];
#else
      uint sbu[BBP / 4];
      {
        __global const uint* src = (__global const uint*)(wrow + (size_t)s * BBP);
#pragma unroll
        for (int i = 0; i < BBP / 8; ++i) {
          const uint2 v = vload2(i, src);
          sbu[2 * i] = v.x;
          sbu[2 * i + 1] = v.y;
        }
      }
      const uchar* p = (const uchar*)sbu;
#endif
      float tq[RG_NP][RG_TH];
#pragma unroll
      for (int ps = 0; ps < RG_NP; ++ps)
#pragma unroll
        for (int m = 0; m < RG_TH; ++m) tq[ps][m] = 0.0f;
      float d = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (s * 256 + 64 * j >= kv) break;  // (columns past kv: padding, Flash Next's down projection; kv % 64 == 0)
        uint lo[8], hi[8];
        int a0, a1, b0, b1, mn0, mn1, hm0, hm1;
        float dl, dmin;
#ifdef RG_VB
        vblock(sbp, 2 * j, kt, lo, &dl, &dmin, &a0, &a1, &mn0, &mn1);
        vblock(sbp, 2 * j + 1, kt, hi, &d, &dmin, &b0, &b1, &hm0, &hm1);
#else
        decode32(p, 2 * j, grid, aux, lo, &a0, &a1, &mn0, &mn1, &dl, &dmin);
        decode32(p, 2 * j + 1, grid, aux, hi, &b0, &b1, &hm0, &hm1, &d, &dmin);
#endif
        // the decoded scales as the W8 header holds them (int8)
        a0 = (int)(char)a0; a1 = (int)(char)a1; b0 = (int)(char)b0; b1 = (int)(char)b1;
#pragma unroll
        for (int ps = 0; ps < RG_NP; ++ps) {  // (-DRG_Q2A: the values' pass, then the residual's, on the same weights)
        __global const char* restrict aqp = aq + (ps ? RG_Q2A : 0);
        __global const float* restrict ascp = asc + (ps ? RG_Q2S : 0);
#ifdef RG_ABSUM
        __global const short* restrict abp = absum + (ps ? RG_Q2B : 0);
#endif
#if RG_TK == 1
        const float avl = ascp[((size_t)s * 8 + 2 * j) * M + tokl], avh = ascp[((size_t)s * 8 + 2 * j + 1) * M + tokl];
#if defined(RG_ABSUM) && RG_MIN
#if RG_ABSUM == 2
        const short4 sm = vload4(0, abp + (((size_t)s * 4 + j) * M + tokl) * 4);
        const int svl = (int)sm.s0 + (int)sm.s1, svh = (int)sm.s2 + (int)sm.s3;
#else
        const size_t ab0 = ((size_t)s * 16 + 4 * j) * M + tokl;
        const int svl = (int)abp[ab0] + (int)abp[ab0 + M];
        const int svh = (int)abp[ab0 + 2 * M] + (int)abp[ab0 + 3 * M];
#endif
#endif
#else
        float avl[RG_TK], avh[RG_TK];
#if defined(RG_ABSUM) && RG_MIN
        int svl[RG_TK], svh[RG_TK];
#endif
#pragma unroll
        for (int k = 0; k < RG_TK; ++k) {
          avl[k] = ascp[((size_t)s * 8 + 2 * j) * M + tokl[k]], avh[k] = ascp[((size_t)s * 8 + 2 * j + 1) * M + tokl[k]];
#if defined(RG_ABSUM) && RG_MIN
#if RG_ABSUM == 2
          const short4 sm = vload4(0, abp + (((size_t)s * 4 + j) * M + tokl[k]) * 4);
          svl[k] = (int)sm.s0 + (int)sm.s1;
          svh[k] = (int)sm.s2 + (int)sm.s3;
#else
          const size_t ab0 = ((size_t)s * 16 + 4 * j) * M + tokl[k];
          svl[k] = (int)abp[ab0] + (int)abp[ab0 + M];
          svh[k] = (int)abp[ab0 + 2 * M] + (int)abp[ab0 + 3 * M];
#endif
#endif
        }
#endif
#if defined(RG_XMX) && (RG_SC32 || RG_MIN || QT == Q6_K)
#if QT == Q6_K
        // (Spec 0003 Track A: exact 16-lane XMX for Q6_K per-16 scales via two half-k DPASes per 32-block; bit-exact to DP4a)
        const int8 blo0 = as_int8((uint8)(lo[0], lo[1], lo[2], lo[3], 0u, 0u, 0u, 0u));
        const int8 blo1 = as_int8((uint8)(0u, 0u, 0u, 0u, lo[4], lo[5], lo[6], lo[7]));
        const int8 bhi0 = as_int8((uint8)(hi[0], hi[1], hi[2], hi[3], 0u, 0u, 0u, 0u));
        const int8 bhi1 = as_int8((uint8)(0u, 0u, 0u, 0u, hi[4], hi[5], hi[6], hi[7]));
#pragma unroll
        for (int tg = 0; tg < RG_TH / 8; ++tg) {
          short al[8], ah[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            __global const ushort* ap = (__global const ushort*)(aqp + (size_t)RG_S(tokl, h0 + tg * 8 + r) * K + s * 256 + j * 64);
            al[r] = as_short(intel_sub_group_block_read_us(ap));
            ah[r] = as_short(intel_sub_group_block_read_us(ap + 16));
          }
          const short8 xal = (short8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]);
          const short8 xah = (short8)(ah[0], ah[1], ah[2], ah[3], ah[4], ah[5], ah[6], ah[7]);
          const int8 x0 = rg_mad(xal, blo0);
          const int8 x1 = rg_mad(xal, blo1);
          const int plo[8] = {
            x0.s0 * (short)a0 + x1.s0 * (short)a1, x0.s1 * (short)a0 + x1.s1 * (short)a1,
            x0.s2 * (short)a0 + x1.s2 * (short)a1, x0.s3 * (short)a0 + x1.s3 * (short)a1,
            x0.s4 * (short)a0 + x1.s4 * (short)a1, x0.s5 * (short)a0 + x1.s5 * (short)a1,
            x0.s6 * (short)a0 + x1.s6 * (short)a1, x0.s7 * (short)a0 + x1.s7 * (short)a1
          };
          const int8 x2 = rg_mad(xah, bhi0);
          const int8 x3 = rg_mad(xah, bhi1);
          const int phi[8] = {
            x2.s0 * (short)b0 + x3.s0 * (short)b1, x2.s1 * (short)b0 + x3.s1 * (short)b1,
            x2.s2 * (short)b0 + x3.s2 * (short)b1, x2.s3 * (short)b0 + x3.s3 * (short)b1,
            x2.s4 * (short)b0 + x3.s4 * (short)b1, x2.s5 * (short)b0 + x3.s5 * (short)b1,
            x2.s6 * (short)b0 + x3.s6 * (short)b1, x2.s7 * (short)b0 + x3.s7 * (short)b1
          };
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int m = tg * 8 + r;
            tq[ps][m] = fma(RG_S(avl, h0 + m), (float)plo[r], fma(RG_S(avh, h0 + m), (float)phi[r], tq[ps][m]));
          }
        }
#else
        // (X1: the tile's 16 tokens as two DPAS row groups of 8; per token the same float steps as below)
        const int8 blo = as_int8((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]));
        const int8 bhi = as_int8((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]));
#pragma unroll
        for (int tg = 0; tg < RG_TH / 8; ++tg) {
          short al[8], ah[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            __global const ushort* ap = (__global const ushort*)(aqp + (size_t)RG_S(tokl, h0 + tg * 8 + r) * K + s * 256 + j * 64);
            al[r] = as_short(intel_sub_group_block_read_us(ap));       // values 0 .. 31 of the chunk
            ah[r] = as_short(intel_sub_group_block_read_us(ap + 16));  // values 32 .. 63
          }
          const short8 xal = (short8)(al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[7]);
          const short8 xah = (short8)(ah[0], ah[1], ah[2], ah[3], ah[4], ah[5], ah[6], ah[7]);
          const int8 x0 = rg_mad(xal, blo);
          const int8 x1 = rg_mad(xah, bhi);
          const int cv0[8] = {x0.s0, x0.s1, x0.s2, x0.s3, x0.s4, x0.s5, x0.s6, x0.s7};
          const int cv1[8] = {x1.s0, x1.s1, x1.s2, x1.s3, x1.s4, x1.s5, x1.s6, x1.s7};
#if RG_MIN && !defined(RG_ABSUM)
          // (Q4_K / Q5_K, 2026-12-08: each token's activation sum over the 32-block, the mins' term, as a DPAS
          //  against ones: every column gets the row's sum, exact in int as the DP4a form's shuffles)
          const int8 s0 = rg_mad(xal, (int8)(0x01010101)), s1 = rg_mad(xah, (int8)(0x01010101));
          const int sv0[8] = {s0.s0, s0.s1, s0.s2, s0.s3, s0.s4, s0.s5, s0.s6, s0.s7};
          const int sv1[8] = {s1.s0, s1.s1, s1.s2, s1.s3, s1.s4, s1.s5, s1.s6, s1.s7};
#endif
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int m = tg * 8 + r;
#if PER32
            res[ps][m] = fma(RG_S(avl, h0 + m) * dl, (float)cv0[r], fma(RG_S(avh, h0 + m) * d, (float)cv1[r], res[ps][m]));
#elif RG_MIN
            // (the DP4a form's steps below, the same integers: bit for bit)
#ifdef RG_ABSUM
            const int sv0_r = RG_S(svl, h0 + m), sv1_r = RG_S(svh, h0 + m);
#else
            const int sv0_r = sv0[r], sv1_r = sv1[r];
#endif
            const float tlo = dl * (float)(cv0[r] * a0) - dmin * (float)(mn0 * sv0_r);
            const float thi = d * (float)(cv1[r] * b0) - dmin * (float)(hm0 * sv1_r);
            res[ps][m] = fma(RG_S(avl, h0 + m), tlo, fma(RG_S(avh, h0 + m), thi, res[ps][m]));
#else
            const float plo = (float)cv0[r] * (float)a0, phi = (float)cv1[r] * (float)b0;
            tq[ps][m] = fma(RG_S(avl, h0 + m), plo, fma(RG_S(avh, h0 + m), phi, tq[ps][m]));
#endif
          }
        }
#endif  // QT == Q6_K
#else
#pragma unroll
        for (int mg = 0; mg < RG_TH; mg += RG_TP) {
          uint aw[RG_TP];
#pragma unroll
          for (int q = 0; q < RG_TP; ++q)
            aw[q] = intel_sub_group_block_read((__global const uint*)(aqp + (size_t)RG_S(tokl, h0 + mg + q) * K + s * 256 + j * 64));
#if RG_SC32 || RG_MIN
          int c0[RG_TP], c1[RG_TP];
#pragma unroll
          for (int q = 0; q < RG_TP; ++q) c0[q] = c1[q] = 0;
#pragma unroll
          for (int w = 0; w < 8; ++w)
#pragma unroll
            for (int q = 0; q < RG_TP; ++q) {
              c0[q] += dot_4x8packed_ss_int(RG_B(aw[q], w), lo[w]);
              c1[q] += dot_4x8packed_ss_int(RG_B(aw[q], w + 8), hi[w]);
            }
#pragma unroll
          for (int q = 0; q < RG_TP; ++q) {
            const int m = mg + q;
#if PER32
            res[ps][m] = fma(RG_S(avl, h0 + m) * dl, (float)c0[q], fma(RG_S(avh, h0 + m) * d, (float)c1[q], res[ps][m]));
#elif RG_MIN
            // (each block's term as the per-tile kernels' moe_term: d x (scale x dot) - dmin x (min x the slot's
            //  activation sum), both products exact in int, then times the block's activation scale into the sum; the
            //  activation sums from the int8 rows: each lane's 4 values, summed over lanes 0-7 and 8-15)
            int sa = dot_4x8packed_ss_int(aw[q], 0x01010101u);
            sa += intel_sub_group_shuffle_xor(sa, 1);
            sa += intel_sub_group_shuffle_xor(sa, 2);
            sa += intel_sub_group_shuffle_xor(sa, 4);
            const int slo = RG_B(sa, 0), shi = RG_B(sa, 8);
            const float tlo = dl * (float)(c0[q] * a0) - dmin * (float)(mn0 * slo);
            const float thi = d * (float)(c1[q] * b0) - dmin * (float)(hm0 * shi);
            res[ps][m] = fma(RG_S(avl, h0 + m), tlo, fma(RG_S(avh, h0 + m), thi, res[ps][m]));
#elif defined(RG_IMUL)
            const int plo = c0[q] * (short)a0, phi = c1[q] * (short)b0;
            tq[ps][m] = fma(RG_S(avl, h0 + m), (float)plo, fma(RG_S(avh, h0 + m), (float)phi, tq[ps][m]));
#else
            // (the scale multiply in float: the int product is exact (abs(c0) < 2^20) and both forms round it once,
            //  so the same values; the int32 multiply is emulated (mul + mach) and broke the DP4a chains: ocloc
            //  IQ3_S 288 -> 764 of 1024 DP4a without a wait; -DRG_IMUL: the int form)
            const float plo = (float)c0[q] * (float)a0, phi = (float)c1[q] * (float)b0;
            tq[ps][m] = fma(RG_S(avl, h0 + m), plo, fma(RG_S(avh, h0 + m), phi, tq[ps][m]));
#endif
          }
#else
          int c0[RG_TP], c1[RG_TP], c2[RG_TP], c3[RG_TP];
#pragma unroll
          for (int q = 0; q < RG_TP; ++q) c0[q] = c1[q] = c2[q] = c3[q] = 0;
#pragma unroll
          for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int q = 0; q < RG_TP; ++q) {
              c0[q] += dot_4x8packed_ss_int(RG_B(aw[q], w), lo[w]);
              c1[q] += dot_4x8packed_ss_int(RG_B(aw[q], w + 4), lo[w + 4]);
              c2[q] += dot_4x8packed_ss_int(RG_B(aw[q], w + 8), hi[w]);
              c3[q] += dot_4x8packed_ss_int(RG_B(aw[q], w + 12), hi[w + 4]);
            }
#pragma unroll
          for (int q = 0; q < RG_TP; ++q) {
            const int m = mg + q;
            const int plo = c0[q] * (short)a0 + c1[q] * (short)a1, phi = c2[q] * (short)b0 + c3[q] * (short)b1;
            tq[ps][m] = fma(RG_S(avl, h0 + m), (float)plo, fma(RG_S(avh, h0 + m), (float)phi, tq[ps][m]));
          }
#endif
        }
#endif  // RG_XMX
        }  // (ps)
      }
#if !PER32 && !RG_MIN
#pragma unroll
      for (int ps = 0; ps < RG_NP; ++ps)
#pragma unroll
        for (int m = 0; m < RG_TH; ++m) res[ps][m] = fma(d, tq[ps][m], res[ps][m]);
#endif
    }
#if RG_TK == 1
    const float rsc = use_scale ? rowscale[rl] : 1.0f;
#else
    float rsc[RG_TK];
#pragma unroll
    for (int k = 0; k < RG_TK; ++k) rsc[k] = use_scale ? rowscale[rl[k]] : 1.0f;
#endif
#pragma unroll
    for (int m = 0; m < RG_TH; ++m) {
#if RG_TK > 1
      if (h0 + m >= nr) continue;  // (continue, not break: the loop unrolls and rsc[] stays in registers; ocloc 26.40
                                   //  bmg-g21 iq4x32 4 -> 0, iq3s32 69 -> 0, iq4x64 146 -> 0 scratch messages)
#else
      if (h0 + m >= nr) break;
#endif
      __global uint* cp = (__global uint*)(C + (size_t)(r0 + h0 + m) * ldc + gc * 16);
#if RG_NP > 1
      // (the two launches' steps: the values' pass stored res x rsc, the residual's added res x rsc to it)
      const float v0 = res[0][m] * RG_S(rsc, h0 + m);
      float v = res[1][m] * RG_S(rsc, h0 + m);
      v += v0;
#else
      float v = res[0][m] * RG_S(rsc, h0 + m);
#endif
      if (accumulate == 1) {
        v += as_float(intel_sub_group_block_read(cp));
      } else if (accumulate == 2) {
        const float g = as_float(intel_sub_group_block_read(cp));
#ifdef MOE_SITU  // (Inkling 2: the gate pass stored the gate unscaled; the gate-up scale on both, then situ)
        const float es = esc_gu[e];
        v = situ_act(g * es, v * es);
#else
        v *= g / (1.0f + exp(-g));
#endif
      }
      intel_sub_group_block_write(cp, as_uint(v));
    }
    }  // (h0)
  }
}
#endif  // RG_SG8
#endif  // MOE_RG

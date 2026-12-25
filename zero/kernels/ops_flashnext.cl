// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. Qwen3.8 Flash Next: hyper-connections, the PLE n-gram table, QSA sparse attention, and the fused
// single-token mixers (hc_down1 / hc_up1).

// ---- Qwen3.8 Flash Next (qwen4exp) hyper-connections (docs/flash-next-spec.md). The residual of a token is HC
// streams of E floats ([M][HC*E], stream c at c*E); E is a multiple of 256, so every superblock of a row lies in
// one stream.

// Single-pass activation quantization helper for ARC_HC_W8_1PASS (-DHC_NO_Q2): matches quant_store16 pass 0
// bit-for-bit while skipping the Q2_AQ rounding-residual plane.
inline void hc_quant_store16_1p(const float* v, int s, int m, int M, int K, __global char* aq, __global float* asc,
                                __global ushort* absum, int act32) {
  const int lane = get_sub_group_local_id();
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  int sum = 0;
  uint pk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q = convert_int_rte(v[i] * inv);
    sum += q;
    pk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
  }
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)m * K + s * 256 + 16 * lane));
#ifdef H8F
  vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]), 0,
           (__global float*)(aq + H8F) + (size_t)m * K + s * 256 + 16 * lane);
#endif
  absum[((size_t)s * 16 + lane) * M + m] = (ushort)(short)sum;
  if (act32) {
    if ((lane & 1) == 0) asc[((size_t)s * 8 + lane / 2) * M + m] = amax / 127.0f;
  } else if (lane == 0) {
    asc[(size_t)s * M + m] = amax / 127.0f;
  }
}

// xn = per-stream RMS norm of res times w ([HC][E]), stored as f32 and quantized for the low-rank down projection
// (K = HC*E); source rows r0 + m. grid (256, M), local (256, 1); rows >= M_valid store zeros.
// -DHC_NORM_CMB (ARC_HC_PREFILL_FUSE=1): fuses the preceding hc_combine (res[m][c] += 2*sigmoid(inject/HC)*out[m])
// into the RMS pass before quantizing, eliminating a full 134 MB/layer read of res and the hc_combine launch. Bit-exact.
// -DHC_NO_Q2 (ARC_HC_W8_1PASS=1): skips writing the Q2_AQ residual plane when hc_down runs 1-pass.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_norm_quant(
#ifdef HC_NORM_CMB
                            __global float* res,
#else
                            __global const float* res,
#endif
                            int r0, __global const float* w, int E, int HC, int M,
                            int M_valid, float eps, __global float* xn, __global char* aq, __global float* asc,
                            __global ushort* absum, int act32
#ifdef HC_NORM_CMB
                            , __global const float* out, __global const float* inject, int cmb_ld, int cmb_off
#endif
                            ) {
  const int m = get_group_id(1), HCE = HC * E, lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const bool valid = m < M_valid;
#ifdef HC_NORM_CMB
  __global float* xr = res + (size_t)(r0 + m) * HCE;
  __global const float* orow = out + (size_t)m * E;
#else
  __global const float* xr = res + (size_t)(r0 + m) * HCE;
#endif
  __local float rs[16];
#if SG == 16
  __local float lbuf[16][256];
#endif
  for (int c = 0; c < HC; ++c) {
    float ss = 0.0f;
    if (valid) {
#ifdef HC_NORM_CMB
      const float wc = 2.0f / (1.0f + exp(-inject[(size_t)m * cmb_ld + cmb_off + c] / (float)HC));
      for (int i = get_local_id(0); i < E; i += get_local_size(0)) {
        const float v = xr[c * E + i] + wc * orow[i];
        xr[c * E + i] = v;
        ss += v * v;
      }
#else
      for (int i = get_local_id(0); i < E; i += get_local_size(0)) ss += xr[c * E + i] * xr[c * E + i];
#endif
    }
    ss = work_group_reduce_add(ss);
    if (get_local_id(0) == 0) rs[c] = rsqrt(ss / E + eps);
  }
#ifdef HC_NORM_CMB
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#else
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (int s = sg; s < HCE / 256; s += get_num_sub_groups()) {
    const int c = (s * 256) / E;
    const float r = rs[c];
    float v[16];
#if SG == 16
    const int sbase = s * 256;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int idx = sbase + k * 16 + lane;
      const float val = valid ? xr[idx] * r * w[idx] : 0.0f;
      xn[(size_t)m * HCE + idx] = val;
      lbuf[sg][k * 16 + lane] = val;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = lbuf[sg][16 * lane + i];
#else
    const int base = s * 256 + 16 * lane;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? xr[base + i] * r * w[base + i] : 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) xn[(size_t)m * HCE + base + i] = v[i];
#endif
#ifdef HC_NO_Q2
    hc_quant_store16_1p(v, s, m, M, HCE, aq, asc, absum, act32);
#else
    quant_store16(v, s, m, M, HCE, aq, asc, absum, act32);
#endif
  }
}

// out[t][n] = W[n] . x[t] in f32 (rows of K floats; K a multiple of 64): a router whose choice int8 inputs would
// change (Gemma 4 26B-A4B: int8 router inputs alone move the reference by KL 0.035). One sub-group per (row, token).
// grid (16 * N, T), local (16, 1). (Defined after gemv_bf16.)
// A router in f32: f32 input rows x [T][K] against BF16 weight rows (Flash Next's precise mode) (the file's own, exact in f32), RT rows x TT tokens
// per sub-group so that each weight and input load serves several products (one row x one token per sub-group, as
// gemv_f32, re-read the weights for every token: 744 ms of a 4K prompt). grid (16 * N / RT, ceil(T / TT)), local (16, 1)
// -DW_F32: f32 weight rows (Gemma 4 26B's router, F32 in its file)
#ifdef W_F32
#define GW_T float
#else
#define GW_T ushort
#endif
#ifndef RT
#define RT 4
#endif
#ifndef TT
#define TT 4
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_bf16(__global const float* x, int K, __global const GW_T* w, int N, int T, __global float* out,
                        int ldo) {
  const int n0 = get_global_id(0) / 16 * RT, t0 = get_global_id(1) * TT, lane = get_sub_group_local_id();
  float acc[RT][TT];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
  for (int i = lane; i < K / 4; i += 16) {
    float4 a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = t0 + t < T ? vload4(i, x + (size_t)(t0 + t) * K) : (float4)0.0f;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#ifdef W_F32
      const float4 b = vload4(i, w + (size_t)min(n0 + r, N - 1) * K);
#else
      const ushort4 u = vload4(i, w + (size_t)min(n0 + r, N - 1) * K);
      const float4 b = (float4)(as_float((uint)u.x << 16), as_float((uint)u.y << 16), as_float((uint)u.z << 16),
                                as_float((uint)u.w << 16));
#endif
#pragma unroll
      for (int t = 0; t < TT; ++t) acc[r][t] += a[t].x * b.x + a[t].y * b.y + a[t].z * b.z + a[t].w * b.w;
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      const float s = sub_group_reduce_add(acc[r][t]);
      if (lane == 0 && n0 + r < N && t0 + t < T) out[(size_t)(t0 + t) * ldo + n0 + r] = s;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))  // (gemv_f32: one 16-lane sub-group per row, see above gemv_bf16)
__kernel void gemv_f32(__global const float* x, int K, __global const float* w, int N, __global float* out, int ldo) {
  const int n = get_global_id(0) / 16, t = get_global_id(1), lane = get_sub_group_local_id();
  if (n >= N) return;
  __global const float4* xr = (__global const float4*)(x + (size_t)t * K);
  __global const float4* wr = (__global const float4*)(w + (size_t)n * K);
  float acc = 0.0f;
  for (int i = lane; i < K / 4; i += 16) {
    const float4 a = xr[i], b = wr[i];
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out[(size_t)t * ldo + n] = acc;
}

// silu(lo / HC) of the low-rank activations ([M][LR], row stride LD), padded with zeros to KP (a multiple of 256) and quantized
// for the up projection. grid (16 * KP / 256, M), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_lo_quant(__global const float* lo, int LR, int LD, int KP, int HC, int M, int M_valid, __global char* aq,
                          __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  const float inv_hc = 1.0f / (float)HC;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = s * 256 + 16 * lane + i;
    v[i] = m < M_valid && k < LR ? silu(lo[(size_t)m * LD + k] * inv_hc) : 0.0f;
  }
#ifdef HC_NO_Q2
  hc_quant_store16_1p(v, s, m, M, KP, aq, asc, absum, act32);
#else
  quant_store16(v, s, m, M, KP, aq, asc, absum, act32);
#endif
}

// The rounding residual of hc_lo_quant (same values and scales: v - q * amax / 127), quantized for a second up pass
// that accumulates (ARC_HC_F32=4: two-pass int8 up input). grid (16 * KP / 256, M), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_lo_quant_res(__global const float* lo, int LR, int LD, int KP, int HC, int M, int M_valid,
                              __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  const float inv_hc = 1.0f / (float)HC;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = s * 256 + 16 * lane + i;
    v[i] = m < M_valid && k < LR ? silu(lo[(size_t)m * LD + k] * inv_hc) : 0.0f;
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] -= (float)convert_int_rte(v[i] * inv) * d;
#ifdef HC_NO_Q2
  hc_quant_store16_1p(v, s, m, M, KP, aq, asc, absum, act32);
#else
  quant_store16(v, s, m, M, KP, aq, asc, absum, act32);
#endif
}

// ARC_HC_W8 (2026-12-08): the down projection's second pass, the rounding residual of hc_norm_quant's int8 rows (the
// same values from xn and the same scales, v - q * amax / 127) quantized again. grid (16 * K / 256, M), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_xn_quant_res(__global const float* xn, int K, int M, int M_valid, __global char* aq,
                              __global float* asc, __global ushort* absum, int act32) {
  const int m = get_global_id(1), s = get_group_id(0), lane = get_sub_group_local_id();
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = m < M_valid ? xn[(size_t)m * K + s * 256 + 16 * lane + i] : 0.0f;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f, d = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] -= (float)convert_int_rte(v[i] * inv) * d;
  quant_store16(v, s, m, M, K, aq, asc, absum, act32);
}

// ARC_HC_W8 (2026-12-08): C[m][n] (+)= W[n] . x[m] for the mixers' Q8S rows (Qwen4's up projections: per 16 values an f32
// scale, the values int8; engine_load.h hc_q8s_rows) against int8 activation rows with one scale per 256 (aq / asc, as
// quant_store16 writes them without act32). Each 16 values' int32 DP4a sum times its weight scale, summed in order,
// times the activation scale, summed over the superblocks; acc: added to C (the residual's second pass).
// HCF_ROWS rows a work-group (16), one column a work-item. grid (256 * ceil(N / 256), ceil(M / HCF_ROWS)), local (256)
#ifndef HCF_ROWS
#define HCF_ROWS 16
#endif
__kernel void hc_gemm_q8s(__global const char* aq, __global const float* asc, int K, __global const uchar* wq, int N,
                          __global float* C, int ldc, int M, int acc) {
  __local int xs[HCF_ROWS * 64];
  __local float xsc[HCF_ROWS];
  const int li = get_local_id(0), ls = get_local_size(0), n = get_global_id(0), m0 = get_group_id(1) * HCF_ROWS,
            nsb = K / 256;
  float out[HCF_ROWS];
#pragma unroll
  for (int t = 0; t < HCF_ROWS; ++t) out[t] = 0.0f;
#if defined(Q2_AQ) && !defined(HC_NO_Q2)
  const int npass = 2;  // (a two-pass model: the residual's rows Q2_AQ bytes / Q2_SC floats further on)
#else
  const int npass = 1;
#endif
  for (int it = 0; it < nsb * npass; ++it) {
    const int sb = it / npass, ps = it % npass;
    __global const char* a = aq;
    __global const float* as = asc;
#if defined(Q2_AQ) && !defined(HC_NO_Q2)
    if (ps) a += Q2_AQ, as += Q2_SC;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 64; i += ls) {
      const int t = i / 64, m = m0 + t;
      xs[i] = m < M ? ((__global const int*)(a + (size_t)m * K + sb * 256))[i % 64] : 0;
    }
    if (li < HCF_ROWS) xsc[li] = m0 + li < M ? as[(size_t)sb * M + m0 + li] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n < N) {
      __global const uchar* p = wq + ((size_t)n * nsb + sb) * 320;
      const float16 s = vload16(0, (__global const float*)p);
      const float sg[16] = {s.s0, s.s1, s.s2, s.s3, s.s4, s.s5, s.s6, s.s7, s.s8, s.s9, s.sa, s.sb, s.sc, s.sd, s.se, s.sf};
      __global const int* q = (__global const int*)(p + 64);
      for (int g = 0; g < 16; ++g) {
        const int4 w = vload4(g, q);
#pragma unroll
        for (int t = 0; t < HCF_ROWS; ++t) {
          int d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g], w.x);
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 1], w.y) + d;
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 2], w.z) + d;
          d = dot_4x8packed_ss_int(xs[t * 64 + 4 * g + 3], w.w) + d;
          out[t] = fma(sg[g] * (float)d, xsc[t], out[t]);
        }
      }
    }
  }
  if (n < N)
#pragma unroll
    for (int t = 0; t < HCF_ROWS; ++t) {
      const int m = m0 + t;
      if (m < M) C[(size_t)m * ldc + n] = acc ? C[(size_t)m * ldc + n] + out[t] : out[t];
    }
}

// The block input: mixed = mean over the streams of xn * sigmoid(gate) ([M][E], f32 and quantized for the block's
// projections, K = E). grid (256, M), local (256, 1) (or (min(256, E/256*16), M) with -DHC_MIX_SLM).
#ifndef HC_MIX_NSG
#define HC_MIX_NSG 16
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_gate_mean_quant(__global const float* xn, __global const float* gate, int E, int HC, int M,
                                 int M_valid, __global float* mixed, __global char* aq, __global float* asc,
                                 __global ushort* absum, int act32) {
  const int m = get_group_id(1), HCE = HC * E, lane = get_sub_group_local_id(), sg = get_sub_group_id();
  const bool valid = m < M_valid;
  const float inv_hc = 1.0f / (float)HC;
#if defined(HC_MIX_SLM) && SG == 16
  __local float lbuf[HC_MIX_NSG][256];
  for (int s = sg; s < E / 256; s += get_num_sub_groups()) {
    const int sbase = s * 256;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int idx = sbase + k * 16 + lane;
      float acc = 0.0f;
      if (valid)
        for (int c = 0; c < HC; ++c) {
          const size_t j = (size_t)m * HCE + c * E + idx;
          acc += xn[j] / (1.0f + exp(-gate[j]));
        }
      const float val = acc * inv_hc;
      mixed[(size_t)m * E + idx] = val;
      lbuf[sg][k * 16 + lane] = val;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = lbuf[sg][16 * lane + i];
    quant_store16(v, s, m, M, E, aq, asc, absum, act32);
  }
#else
  for (int s = sg; s < E / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    // (each lane's 16 values with one vector load per stream: read value by value, a load instruction touched 16
    //  cache lines for 4 bytes each; Flash Next, 2048-row chunk: 45 -> 3.7 ms, bit-identical)
    float16 acc = (float16)0.0f;
    if (valid)
      for (int c = 0; c < HC; ++c) {
        const size_t j = (size_t)m * HCE + c * E + base;
        acc += vload16(0, xn + j) / (1.0f + exp(-vload16(0, gate + j)));
      }
    float v[16];
    vstore16(acc * inv_hc, 0, v);
    vstore16(acc * inv_hc, 0, mixed + (size_t)m * E + base);
    quant_store16(v, s, m, M, E, aq, asc, absum, act32);
  }
#endif
}

// The mixers of a prompt chunk with f32 activations (ARC_HC_F32; single tokens always take f32: hc_down1 / hc_up1):
// C[m][n] = W[n] . x_m for the Q8 superblock rows of hc_down / hc_up (272 bytes per 256 values: 8 f16 scales, one
// per 32 values, then the 256 int8 values in order; q8sb_dot reads them through the HC_XT order of its inputs). A lane per output column n, a
// work-group 256 columns x HCF_TM rows: the rows' 256 inputs of a superblock go through local memory once per
// work-group. lo_in: the inputs are silu(lo / HC) of the low-rank values (k < LR of rows of stride ld_in, zero up to
// K), else x rows of stride ld_in. grid (256 * ceil(N / 256), ceil(M / HCF_TM)), local (256, 1).
#ifndef HCF_TM
// -DHC_Q8S (2026-12-07, Qwen4's up projections, Q6_K in its file): 320 bytes a superblock, 16 f32 scales (one per 16
// values: the Q6_K sub-block's d x sc) then the 256 int8 values (q - 32) in order. s x q is the file's value exactly,
// so with each product taken as (s x q) x x the sums are the f32 rows' bit for bit, at 0.31 of their bytes. The Q8_0
// form otherwise: 8 f16 scales (one per 32 values), then the values, 272 bytes
#if defined(HC_Q8S)
#define HC_SBB 320
#define HC_SBQ 64
#define HC_SBD(p, l) (((__global const float*)(p))[l])
#elif defined(HC_Q6_0)
#define HC_SBB 208
#define HC_SBQ 16
#define HC_SBD(p, l) vload_half((l) / 2, (__global const half*)(p))
#elif defined(HC_Q5_0X)
#define HC_SBB 176
#define HC_SBQ 16
#define HC_SBD(p, l) vload_half((l) / 2, (__global const half*)(p))
#elif defined(HC_Q4_0)
#define HC_SBB 144
#define HC_SBQ 16
#define HC_SBD(p, l) vload_half((l) / 2, (__global const half*)(p))
#else
#define HC_SBB 272
#define HC_SBQ 16
#define HC_SBD(p, l) vload_half((l) / 2, (__global const half*)(p))
#endif
// -DHC_BF16 (Flash Next): the mixer rows as the file's BF16 values, exact, in their natural order (256 per
// superblock, lane l the 16 values 16 l ..): the same lane / input pairing as q8sb_dot, no scale
inline float bf16_at(uint w, int odd) { return as_float(odd ? (w & 0xFFFF0000u) : (w << 16)); }
inline float bf16sb_dot(__global const ushort* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const uint8 q = vload8(lane, (__global const uint*)p);
  const uint w[8] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += bf16_at(w[j / 2], j % 2) * x[16 * j + lane];
  return acc;
}
inline float bf16sb_dot_v(__global const ushort* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const uint8 q = 16 * lane < nv ? vload8(lane, (__global const uint*)p) : (uint8)0;
  const uint w[8] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += bf16_at(w[j / 2], j % 2) * x[16 * j + lane];
  return acc;
}

inline float f32sb_dot(__global const float* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const float16 q = 16 * lane < nv ? vload16(lane, p) : (float16)0.0f;
  const float w[16] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7,
                       q.s8, q.s9, q.sa, q.sb, q.sc, q.sd, q.se, q.sf};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += w[j] * x[16 * j + lane];
  return acc;
}

#define HCF_TM 16
#endif
#ifndef HCF_ROWS  // (rows a work-group: a host define, -DHCF_ROWS (engine_flashnext.h); each output summed by one
#define HCF_ROWS HCF_TM  //  work-item in the same order at any value, so bit-identical)
#endif
// (HCF_NB, 2026-11-22: output columns a work-item, a host define. Each input value is read from local memory once into
//  a register for all of them: with one column, every multiply-add waited on a local read, and the BF16 rows' f32
//  GEMMs took 37 % of Flash Next's prompt on the laptop (5,974 ms against the int8 mixers' 953, 2K tokens; a B70 11 %
//  slower with them, #73). Each output is still one work-item's sum over k in the same order: bit-identical at any
//  HCF_NB. The work-group's size need not be 256: the fill loop strides by it)
#ifndef HCF_NB
#define HCF_NB 1
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_gemm_f32(__global const float* x, int ld_in, int K, int lo_in, int LR, int HC,
                          __global const uchar* wq, int N, __global float* C, int ldc, int M) {
  __local float xs[HCF_ROWS * 256];
  const int li = get_local_id(0), ls = get_local_size(0), n0 = get_global_id(0) * HCF_NB,
            m0 = get_group_id(1) * HCF_ROWS, nsb = K / 256;
  const float inv_hc = 1.0f / (float)HC;
  float acc[HCF_NB][HCF_ROWS];
#pragma unroll
  for (int c = 0; c < HCF_NB; ++c)
#pragma unroll
    for (int t = 0; t < HCF_ROWS; ++t) acc[c][t] = 0.0f;
  for (int sb = 0; sb < nsb; ++sb) {
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = li; i < HCF_ROWS * 256; i += ls) {
      const int t = i / 256, k = sb * 256 + i % 256, m = m0 + t;
      float v = 0.0f;
      if (m < M) {
        if (lo_in) v = k < LR ? silu(x[(size_t)m * ld_in + k] * inv_hc) : 0.0f;
        else v = x[(size_t)m * ld_in + k];
      }
      xs[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n0 < N) {
      // (a column past N reads row N - 1 again and is never stored)
#if defined(HC_F32)
      __global const float* p[HCF_NB];
#elif defined(HC_BF16)
      __global const uint* p[HCF_NB];
#else
      __global const uchar* p[HCF_NB];
#endif
#pragma unroll
      for (int c = 0; c < HCF_NB; ++c) {
        const int n = min(n0 + c, N - 1);
#if defined(HC_F32)
        p[c] = (__global const float*)wq + ((size_t)n * nsb + sb) * 256;
#elif defined(HC_BF16)
        p[c] = (__global const uint*)((__global const ushort*)wq + ((size_t)n * nsb + sb) * 256);
#else
        p[c] = wq + ((size_t)n * nsb + sb) * HC_SBB;
#endif
      }
      for (int l = 0; l < 16; ++l) {
        if (lo_in && sb * 256 + 16 * l >= LR) break;  // (the up projection's zero padding past LR)
#if defined(HC_F32)
        float wf[HCF_NB][16];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          const float16 q = vload16(l, p[c]);
          wf[c][0] = q.s0, wf[c][1] = q.s1, wf[c][2] = q.s2, wf[c][3] = q.s3, wf[c][4] = q.s4, wf[c][5] = q.s5;
          wf[c][6] = q.s6, wf[c][7] = q.s7, wf[c][8] = q.s8, wf[c][9] = q.s9, wf[c][10] = q.sa, wf[c][11] = q.sb;
          wf[c][12] = q.sc, wf[c][13] = q.sd, wf[c][14] = q.se, wf[c][15] = q.sf;
        }
#elif defined(HC_BF16)
        uint w8[HCF_NB][8];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          const uint8 q = vload8(l, p[c]);
          w8[c][0] = q.s0, w8[c][1] = q.s1, w8[c][2] = q.s2, w8[c][3] = q.s3;
          w8[c][4] = q.s4, w8[c][5] = q.s5, w8[c][6] = q.s6, w8[c][7] = q.s7;
        }
#elif defined(HC_Q6_0) || defined(HC_Q5_0X) || defined(HC_Q4_0)
        float d[HCF_NB];
        uint w4[HCF_NB][4];
        uint qh[HCF_NB];
        const int ib = l >> 1, hi = l & 1;
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          d[c] = HC_SBD(p[c], l);
          const uint4 q = vload4(0, (__global const uint*)(p[c] + 16 + 16 * ib));
          w4[c][0] = q.x, w4[c][1] = q.y, w4[c][2] = q.z, w4[c][3] = q.w;
#if defined(HC_Q6_0)
          qh[c] = ((__global const uint*)(p[c] + 144))[2 * ib + hi];
#elif defined(HC_Q5_0X)
          qh[c] = ((__global const uint*)(p[c] + 144))[ib];
#else
          qh[c] = 0u;
#endif
        }
#else
        float d[HCF_NB];
        uint w4[HCF_NB][4];
#pragma unroll
        for (int c = 0; c < HCF_NB; ++c) {
          d[c] = HC_SBD(p[c], l);
          const uint4 q = vload4(0, (__global const uint*)(p[c] + HC_SBQ + 16 * l));
          w4[c][0] = q.x, w4[c][1] = q.y, w4[c][2] = q.z, w4[c][3] = q.w;
        }
#endif
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int k = 16 * l + j;
          float xv[HCF_ROWS];
#pragma unroll
          for (int t = 0; t < HCF_ROWS; ++t) xv[t] = xs[t * 256 + k];
#pragma unroll
          for (int c = 0; c < HCF_NB; ++c) {
#if defined(HC_F32)
            const float w = wf[c][j];
#elif defined(HC_BF16)
            const float w = bf16_at(w8[c][j / 2], j % 2);
#elif defined(HC_Q6_0)
            const int kw = j >> 2, mb = j & 3;
            const int lo4 = (int)((w4[c][kw] >> (8 * mb + 4 * hi)) & 0xFu);
            const int hi2 = (int)(((qh[c] >> (8 * mb + 2 * kw)) & 0x3u) << 4);
            const float w = d[c] * (float)((lo4 | hi2) - 32);
#elif defined(HC_Q5_0X)
            const int kw = j >> 2, mb = j & 3;
            const int lo4 = (int)((w4[c][kw] >> (8 * mb + 4 * hi)) & 0xFu);
            const int hi1 = (int)(((qh[c] >> (8 * mb + 4 * hi + kw)) & 1u) << 4);
            const float w = d[c] * (float)((lo4 | hi1) - 16);
#elif defined(HC_Q4_0)
            const int kw = j >> 2, mb = j & 3;
            const int lo4 = (int)((w4[c][kw] >> (8 * mb + 4 * hi)) & 0xFu);
            const float w = d[c] * (float)(lo4 - 8);
#else
            const float w = d[c] * (float)(char)((w4[c][j / 4] >> (8 * (j % 4))) & 0xFF);
#endif
#pragma unroll
            for (int t = 0; t < HCF_ROWS; ++t) acc[c][t] += w * xv[t];
          }
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < HCF_NB; ++c)
    if (n0 + c < N)
#pragma unroll
      for (int t = 0; t < HCF_ROWS; ++t)
        if (m0 + t < M) C[(size_t)(m0 + t) * ldc + n0 + c] = acc[c][t];
}

// res[m][c] += 2 sigmoid(inject[m][c] / HC) * out[m] for rows < M_valid (inject logits: column off of rows of stride
// ld). grid (HC * E, M_valid).
__kernel void hc_combine(__global float* res, __global const float* out, __global const float* inject, int ld,
                         int off, int E, int HC) {
#ifdef HC_VEC4
  const int j4 = get_global_id(0), m = get_global_id(1), E4 = E >> 2, c = j4 / E4, i4 = j4 % E4;
  const float w = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + c] / (float)HC));
  const float4 o = vload4(i4, out + (size_t)m * E);
  __global float* dst = res + (size_t)m * HC * E;
  vstore4(vload4(j4, dst) + w * o, j4, dst);
#else
  const int j = get_global_id(0), m = get_global_id(1), c = j / E, i = j % E;
  const float w = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + c] / (float)HC));
  res[(size_t)m * HC * E + j] += w * out[(size_t)m * E + i];
#endif
}
// hc_combine and the next mixer's per-stream 1 / rms in one (ARC_HC_RINV, 2026-12-07): work-group (c, m) adds stream
// c of row m as hc_combine does, and sums the squares of the new values as hc_down1's prologue sums them (the same
// sub-group size, thread stride, order and work-group reduction: the same rinv bit for bit), so hc_down1 -DHC_RINV
// reads rinv instead of 136 work-groups each summing a stream again. grid (256, HC, M_valid), local (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_combine_rms(__global float* res, __global const float* out, __global const float* inject, int ld,
                             int off, int E, int HC, float eps, __global float* rinv) {
  const int li = get_local_id(0), ls = get_local_size(0), c = get_group_id(1), m = get_group_id(2);
  const float w = 2.0f / (1.0f + exp(-inject[(size_t)m * ld + off + c] / (float)HC));
  __global float* xr = res + (size_t)m * HC * E;
  float ss = 0.0f;
  for (int i = li; i < E; i += ls) {
    xr[c * E + i] += w * out[(size_t)m * E + i];
    const float v = xr[c * E + i];
    ss += v * v;
  }
  ss = work_group_reduce_add(ss);
  if (li == 0) rinv[m * HC + c] = rsqrt(ss / E + eps);
}

// per-32 activation scales [K/32][M] -> [M][K/32] (the per-tile expert gate / up kernel, -DASCT, reads a token's
// scales side by side). grid (K/32 rounded up to 16, M).
__kernel void asc_transpose(__global const float* asc, int M, int KB, __global float* asct) {
  const int b = get_global_id(0), m = get_global_id(1);
  if (b < KB) asct[(size_t)m * KB + b] = asc[(size_t)b * M + m];
}

// the mean of the HC streams per row (Flash Next's DFlash2 features). grid (E, M_valid).
__kernel void hc_mean(__global const float* res, int E, int HC, __global float* out) {
  const int i = get_global_id(0), m = get_global_id(1);
  float s = 0.0f;
  for (int c = 0; c < HC; ++c) s += res[((size_t)m * HC + c) * E + i];
  out[(size_t)m * E + i] = s / (float)HC;
}

// ---- Flash Next PLE (n-gram embedding block of one layer; docs/flash-next-spec.md, llama.cpp qwen4exp)
// Per row m < M_valid and stream c: s = <rmsnorm(key_c) * wk_c, rmsnorm(res_c) * wq_c> / sqrt(E), gate =
// sigmoid(sign(s) * sqrt(max(|s|, 1e-6))), gated_c = value * gate, nrm_c = rmsnorm(gated_c) * wc_c.
// key [M][HC*E], value [M][E], res [M][HC*E]; gated, nrm [M][HC*E]. grid (256, M_valid), local (256, 1).
__kernel void ple_gate(__global const float* key, __global const float* value, __global const float* res,
                       __global const float* wk, __global const float* wq, __global const float* wc, int E, int HC,
                       float eps, __global float* gated, __global float* nrm) {
  const int m = get_group_id(1), HCE = HC * E, li = get_local_id(0), ls = get_local_size(0);
  __global const float* kr = key + (size_t)m * HCE;
  __global const float* qr = res + (size_t)m * HCE;
  __global const float* vr = value + (size_t)m * E;
  for (int c = 0; c < HC; ++c) {
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (int i = li; i < E; i += ls) {
      const float a = kr[c * E + i], b = qr[c * E + i];
      kk += a * a;
      qq += b * b;
      kq += a * wk[c * E + i] * b * wq[c * E + i];
    }
    kk = work_group_reduce_add(kk);
    qq = work_group_reduce_add(qq);
    kq = work_group_reduce_add(kq);
    const float s = kq * rsqrt(kk / E + eps) * rsqrt(qq / E + eps) / sqrt((float)E);
    const float g = 1.0f / (1.0f + exp(-(s < 0.0f ? -1.0f : s > 0.0f ? 1.0f : 0.0f) * sqrt(fmax(fabs(s), 1e-6f))));
    float gg = 0.0f;
    for (int i = li; i < E; i += ls) {
      const float v = vr[i] * g;
      gated[(size_t)m * HCE + c * E + i] = v;
      gg += v * v;
    }
    gg = work_group_reduce_add(gg);
    const float r = rsqrt(gg / E + eps);
    for (int i = li; i < E; i += ls) nrm[(size_t)m * HCE + c * E + i] = vr[i] * g * r * wc[c * E + i];
  }
}

// res[m][ch] += gated[m][ch] + silu(sum_k w[ch][k] * nrm(m - (NTAP-1-k) * DIL)[ch]) for rows < T: a depthwise causal
// conv over the rows of this chunk and, before them, the history hist [HIST][HCE] (the last HIST rows of earlier
// positions, oldest first; zeros at the start of a sequence). grid (HCE, T).
__kernel void ple_conv_add(__global float* res, __global const float* gated, __global const float* nrm,
                           __global const float* hist, __global const float* w, int HCE, int NTAP, int DIL, int HIST) {
  const int ch = get_global_id(0), m = get_global_id(1);
  float acc = 0.0f;
  for (int k = 0; k < NTAP; ++k) {
    const int t = m - (NTAP - 1 - k) * DIL;
    const float v = t >= 0 ? nrm[(size_t)t * HCE + ch] : t + HIST >= 0 ? hist[(size_t)(t + HIST) * HCE + ch] : 0.0f;
    acc += w[(size_t)ch * NTAP + k] * v;
  }
  res[(size_t)m * HCE + ch] += gated[(size_t)m * HCE + ch] + acc / (1.0f + exp(-acc));
}

// hist = the last HIST rows of [hist; nrm[0..T)], in place (each work-item owns one channel). grid (HCE).
__kernel void ple_hist_update(__global float* hist, __global const float* nrm, int HCE, int T, int HIST) {
  const int ch = get_global_id(0);
  float h[16];
  for (int j = 0; j < HIST; ++j) {
    const int t = T - HIST + j;  // row of the combined sequence relative to the chunk start
    h[j] = t >= 0 ? nrm[(size_t)t * HCE + ch] : hist[(size_t)(t + HIST) * HCE + ch];
  }
  for (int j = 0; j < HIST; ++j) hist[(size_t)j * HCE + ch] = h[j];
}

// ---- Flash Next QSA (sparse attention, llama.cpp qwen4exp build_qsa_sel; docs/flash-next-spec.md). The indexer keys
// of blocks of QR consecutive positions are pooled (mean of the raw keys, RMS norm, RoPE at the block's first
// position); a query scores every complete block it can see (sum over the indexer heads of relu(q . k) / sqrt(dim))
// and attends to the keys of its top blocks and of its incomplete tail block. Indexer rows ixo [M][ldx]: raw key
// (QD floats) at column 0, the QH query heads after it. A lane holds dims lane + 16 j (QD = 128): RoPE pairs (i, i +
// n_rot / 2) are then in one lane.
#ifndef QD
#define QD 128
#endif
#ifndef QR  // (block size and indexer heads: the engine passes the model's)
#define QR 4
#endif
#ifndef QH
#define QH 4
#endif
#define QJ (QD / 16)
// p: the rotary positions (t, h, w); a text row's three are equal. Pair i takes h when i % 3 == 1 and i < 3 sect.y,
// w when i % 3 == 2 and i < 3 sect.z, else t: the interleaved M-RoPE of attn_prep (ops_attn.cl) and llama.cpp's
// IMROPE, which rotates the indexer's queries and pooled keys as it rotates attention's (2026-12-04, fix/qsa-mrope)
inline void qsa_norm_rope(float* v, __global const float* w, float eps, int3 p, float theta_scale, int n_rot, int4 sect) {
  const int lane = get_sub_group_local_id(), sn_all = sect.x + sect.y + sect.z + sect.w;
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < QJ; ++j) ss += v[j] * v[j];
  const float r = rsqrt(sub_group_reduce_add(ss) / QD + eps);
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] *= r * w[lane + 16 * j];
  const int jh = n_rot / 32;  // (pairs (i, i + n_rot / 2): lane values j, j + jh; n_rot a multiple of 32)
#pragma unroll
  for (int j = 0; j < QJ; ++j)
    if (j < jh) {
      const int fi = lane + 16 * j, sector = sn_all > 0 ? fi % sn_all : 0;
      const int pc = (sector % 3 == 1 && sector < 3 * sect.y) ? p.y : (sector % 3 == 2 && sector < 3 * sect.z) ? p.z : p.x;
      const float theta = (float)pc * pow(theta_scale, (float)fi);
      const float c = cos(theta), sn = sin(theta), a = v[j], b = v[j + jh];
      v[j] = a * c - b * sn;
      v[j + jh] = a * sn + b * c;
    }
}
// the rotary positions of the chunk's row r (cache position pos0 + r): its own (t, h, w) with use_rpos (image rows),
// else the cache position plus rope_shift (text, after images shifted), as attn_prep takes them
inline int3 qsa_row_pos(int pos0, int r, int rope_shift, __global const int* rpos, int use_rpos) {
  if (use_rpos) return (int3)(rpos[3 * r], rpos[3 * r + 1], rpos[3 * r + 2]);
  const int p = pos0 + r + rope_shift;
  return (int3)(p, p, p);
}
// The tail state's page also keeps, after the QR - 1 keys, the rotary positions of the incomplete block's first member
// less its cache position (3 ints; 0 0 0 for text without a shift, so a state saved before they were kept reads right):
// a block whose first member came in an earlier pass is pooled at that member's positions.
#define QSA_TAIL_POS(tail) ((__global int*)((tail) + (QR - 1) * QD))
// pooled keys of the blocks b0 .. b0 + get_num_groups(0) - 1 (complete within positions < pos0 + T); positions
// before pos0 come from the tail state (positions pos0 / QR * QR .. pos0 - 1). Each rotated at its first member's
// positions (llama.cpp's new_pool_pos). grid (16 * blocks), local (16).
__attribute__((intel_reqd_sub_group_size(16)))
// (-DQSA_PRE, the QSA 27B: each raw key of the chunk RMS-normed with kp, indexer.k_norm.pre_weight, before it is
//  summed; the tail's keys were normed when qsa_tail kept them)
__kernel void qsa_pool(__global const float* ixo, int ldx, int pos0, __global const float* tail, __global const float* kn,
                       int b0, float eps, float theta_scale, int n_rot, __global float* pk, __global const float* kp,
                       int rope_shift, __global const int* rpos, int use_rpos, int4 sect
#ifdef KV_PAGED
                       , __global const int* ptab
#endif
                       ) {
  const int b = b0 + get_group_id(0), lane = get_sub_group_local_id(), t0 = pos0 / QR * QR;
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = 0.0f;
  for (int i = 0; i < QR; ++i) {
    const int p = b * QR + i;
#ifdef QSA_PRE
    if (p >= pos0) {
      float m[QJ], ss = 0.0f;
#pragma unroll
      for (int j = 0; j < QJ; ++j) {
        m[j] = ixo[(size_t)(p - pos0) * ldx + lane + 16 * j];
        ss += m[j] * m[j];
      }
      const float r = rsqrt(sub_group_reduce_add(ss) / QD + eps);
#pragma unroll
      for (int j = 0; j < QJ; ++j) v[j] += m[j] * r * kp[lane + 16 * j];
      continue;
    }
#endif
#pragma unroll
    for (int j = 0; j < QJ; ++j) v[j] += p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + lane + 16 * j] : tail[(p - t0) * QD + lane + 16 * j];
  }
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] *= 1.0f / QR;
  const int pf = b * QR;  // (the first member)
  __global const int* td = QSA_TAIL_POS((__global float*)tail);
  const int3 rp = pf >= pos0 ? qsa_row_pos(pos0, pf - pos0, rope_shift, rpos, use_rpos) : (int3)(pf + td[0], pf + td[1], pf + td[2]);
  qsa_norm_rope(v, kn, eps, rp, theta_scale, n_rot, sect);
#ifdef KV_PAGED
#ifndef QR
#define QR 16
#endif
#define QSA_PP (16 / QR)
#define QSA_BLK_IX(b_) (ptab[(b_) / QSA_PP] * QSA_PP + ((b_) % QSA_PP))
#else
#define QSA_BLK_IX(b_) (b_)
#endif
#pragma unroll
  for (int j = 0; j < QJ; ++j) pk[(size_t)QSA_BLK_IX(b) * QD + lane + 16 * j] = v[j];
}
// the tail state after the chunk: raw keys of positions (pos0 + T) / QR * QR .. pos0 + T - 1. grid (QD), one group.
// (-DQSA_PRE: a key taken from the chunk RMS-normed with kp first, as qsa_pool norms it; the branch is the same for
//  every work-item of the group, so the reduction is reached by all)
// The first member's positions (QSA_TAIL_POS) are written when it is in this chunk; one that came earlier keeps them.
__kernel void qsa_tail(__global const float* ixo, int ldx, int pos0, int T, __global float* tail, __global const float* kp,
                       float eps, int rope_shift, __global const int* rpos, int use_rpos) {
  const int d = get_global_id(0), t0 = pos0 / QR * QR, n0 = (pos0 + T) / QR * QR;
  if (d == 0 && n0 >= pos0 && n0 < pos0 + T) {  // (qsa_pool read the old ones in an earlier launch)
    const int3 rp = qsa_row_pos(pos0, n0 - pos0, rope_shift, rpos, use_rpos);
    __global int* td = QSA_TAIL_POS(tail);
    td[0] = rp.x - n0;
    td[1] = rp.y - n0;
    td[2] = rp.z - n0;
  }
  float h[QR];
  for (int i = 0; i < QR - 1; ++i) {
    const int p = n0 + i;
#ifdef QSA_PRE
    if (p < pos0 + T && p >= pos0) {
      const float x = ixo[(size_t)(p - pos0) * ldx + d];
      h[i] = x * rsqrt(work_group_reduce_add(x * x) / QD + eps) * kp[d];
      continue;
    }
#endif
    h[i] = p >= pos0 + T ? 0.0f : p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + d] : tail[(p - t0) * QD + d];
  }
  for (int i = 0; i < QR - 1; ++i) tail[i * QD + d] = h[i];
}
// indexer queries: RMS norm + RoPE per head. grid (16 * QH, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_q(__global const float* ixo, int ldx, int pos0, __global const float* qn, float eps, float theta_scale,
                    int n_rot, __global float* qx, int rope_shift, __global const int* rpos, int use_rpos, int4 sect) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = ixo[(size_t)m * ldx + QD + hh * QD + lane + 16 * j];
  qsa_norm_rope(v, qn, eps, qsa_row_pos(pos0, m, rope_shift, rpos, use_rpos), theta_scale, n_rot, sect);
#pragma unroll
  for (int j = 0; j < QJ; ++j) qx[((size_t)m * QH + hh) * QD + lane + 16 * j] = v[j];
}
#ifndef QSA_PRE
// qsa_q and qsa_tail in one launch (step 2 of the decode attention, 2026-12-09): groups 0 .. QH - 1 of each row as
// qsa_q; group QH of row 0 keeps the tail as qsa_tail (copies only without -DQSA_PRE: the same values), a lane's dims
// d = lane + 16 j. The other rows' group QH returns. grid (16 * (QH + 1), T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_tq(__global const float* ixo, int ldx, int pos0, __global const float* qn, float eps, float theta_scale,
                     int n_rot, __global float* qx, int rope_shift, __global const int* rpos, int use_rpos, int4 sect,
                     int T, __global float* tail) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  if (hh == QH) {
    if (m != 0) return;
    const int t0 = pos0 / QR * QR, n0 = (pos0 + T) / QR * QR;
    if (lane == 0 && n0 >= pos0 && n0 < pos0 + T) {  // (qsa_pool read the old ones in an earlier launch)
      const int3 rp = qsa_row_pos(pos0, n0 - pos0, rope_shift, rpos, use_rpos);
      __global int* td = QSA_TAIL_POS(tail);
      td[0] = rp.x - n0;
      td[1] = rp.y - n0;
      td[2] = rp.z - n0;
    }
    float h[QR][QJ];
    for (int i = 0; i < QR - 1; ++i) {
      const int p = n0 + i;
#pragma unroll
      for (int j = 0; j < QJ; ++j) {
        const int d = lane + 16 * j;
        h[i][j] = p >= pos0 + T ? 0.0f : p >= pos0 ? ixo[(size_t)(p - pos0) * ldx + d] : tail[(p - t0) * QD + d];
      }
    }
    for (int i = 0; i < QR - 1; ++i)
#pragma unroll
      for (int j = 0; j < QJ; ++j) tail[i * QD + lane + 16 * j] = h[i][j];
    return;
  }
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = ixo[(size_t)m * ldx + QD + hh * QD + lane + 16 * j];
  qsa_norm_rope(v, qn, eps, qsa_row_pos(pos0, m, rope_shift, rpos, use_rpos), theta_scale, n_rot, sect);
#pragma unroll
  for (int j = 0; j < QJ; ++j) qx[((size_t)m * QH + hh) * QD + lane + 16 * j] = v[j];
}
#endif
// scores of rows r0 .. r0 + R - 1 against the blocks they see (else -1). grid (blocks rounded to 64, R), local (64, 1).
__kernel void qsa_score(__global const float* qx, __global const float* pk, int r0, int pos0, __global float* sc, int lds
#ifdef KV_PAGED
                        , __global const int* ptab
#endif
                        ) {
  const int b = get_global_id(0), i = get_global_id(1), m = r0 + i, nv = (pos0 + m + 1) / QR;
  __local float q[QH * QD];
  for (int k = get_local_id(0); k < QH * QD; k += get_local_size(0)) q[k] = qx[(size_t)m * QH * QD + k];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (b >= lds) return;
  float s = -1.0f;
  if (b < nv) {
    __global const float4* kp = (__global const float4*)(pk + (size_t)QSA_BLK_IX(b) * QD);
    s = 0.0f;
    for (int hh = 0; hh < QH; ++hh) {
      float d = 0.0f;
      for (int k = 0; k < QD / 4; ++k) {
        const float4 kv = kp[k];
        d += q[hh * QD + 4 * k] * kv.x + q[hh * QD + 4 * k + 1] * kv.y + q[hh * QD + 4 * k + 2] * kv.z + q[hh * QD + 4 * k + 3] * kv.w;
      }
      s += fmax(d, 0.0f);
    }
    s *= rsqrt((float)QD);
  }
  sc[(size_t)i * lds + b] = s;
}
// qsa_score for QRT rows at a time: each block's keys are read once for the QRT rows (qsa_score reads them once per
// row: the whole pooled key array per row, ~64 GB per layer of a 32K prompt). Per row and head the same sum in the
// same order (k ascending, then the heads), so the scores are the same. grid (blocks rounded to 64, ceil(R / QRT)),
// local (64, 1).
#ifndef QRT
#define QRT 8
#endif
__kernel void qsa_score_rt(__global const float* qx, __global const float* pk, int r0, int pos0, int R,
                           __global float* sc, int lds
#ifdef KV_PAGED
                           , __global const int* ptab
#endif
                           ) {
  const int b = get_global_id(0), i0 = get_global_id(1) * QRT;
  __local float q[QRT * QH * QD];
  for (int k = get_local_id(0); k < QRT * QH * QD; k += get_local_size(0)) {
    const int r = k / (QH * QD);
    q[k] = i0 + r < R ? qx[(size_t)(r0 + i0 + r) * QH * QD + k % (QH * QD)] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (b >= lds) return;
  float d[QRT][QH];
#pragma unroll
  for (int r = 0; r < QRT; ++r)
#pragma unroll
    for (int hh = 0; hh < QH; ++hh) d[r][hh] = 0.0f;
  __global const float4* kp = (__global const float4*)(pk + (size_t)QSA_BLK_IX(b) * QD);
  for (int k = 0; k < QD / 4; ++k) {
    const float4 kv = kp[k];
#pragma unroll
    for (int r = 0; r < QRT; ++r)
#pragma unroll
      for (int hh = 0; hh < QH; ++hh) {
        __local const float* qq = q + (r * QH + hh) * QD + 4 * k;
        d[r][hh] += qq[0] * kv.x + qq[1] * kv.y + qq[2] * kv.z + qq[3] * kv.w;
      }
  }
#pragma unroll
  for (int r = 0; r < QRT; ++r) {
    const int i = i0 + r, nv = (pos0 + r0 + i + 1) / QR;
    if (i >= R) break;
    float s = -1.0f;
    if (b < nv) {
      s = 0.0f;
#pragma unroll
      for (int hh = 0; hh < QH; ++hh) s += fmax(d[r][hh], 0.0f);
      s *= rsqrt((float)QD);
    }
    sc[(size_t)i * lds + b] = s;
  }
}
// the mask of row r0 + i: its top `ntop` visible blocks (ties: the lower blocks), all of them when it sees no more.
// Exact selection by a radix select on the score bits (scores >= 0, so their bits sort as the values). mask
// [M][qmw] words, bit b = block b. grid (256, R), local (256, 1).
// -DQSA_LIST (up to 8 rows, the attention plan's qsl, 2026-12-09): also the row's tiles of 16 keys that hold a key
// the attention sees, in order, for attn_fa -DFA_QLIST's split: tl[row * tls] the count, then the tile indices. The
// complete blocks' tiles from the mask bits this work-group writes, then every tile of the incomplete tail (always
// seen; a tile across the last complete block's end counts as the tail's). The mask is written as before
#ifndef QSA_LW
#define QSA_LW 8  // (a thread's mask words at most: 256 x 8 x 32 blocks)
#endif
__kernel void qsa_select(__global const float* sc, int lds, int r0, int pos0, int ntop, __global uint* mask, int qmw
#ifdef QSA_LIST
                         , __global int* tl, int tls
#endif
                         ) {
  const int i = get_group_id(1), m = r0 + i, lid = get_local_id(0), nv = (pos0 + m + 1) / QR;
  __global const uint* su = (__global const uint*)(sc + (size_t)i * lds);
  __local uint hist[256];
  __local uint sel[2];  // prefix, rank left
  uint prefix = 0, pmask = 0, k = (uint)ntop;
  const bool all = nv <= ntop;
  if (!all)
    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[lid] = 0;
      barrier(CLK_LOCAL_MEM_FENCE);
      for (int b = lid; b < nv; b += 256) {
        const uint u = su[b];
        if ((u & pmask) == prefix) atomic_inc(&hist[(u >> shift) & 255]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (lid == 0) {
        uint cum = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
          if (cum + hist[bin] >= k) break;
          cum += hist[bin];
        }
        sel[0] = prefix | ((uint)bin << shift);
        sel[1] = k - cum;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      prefix = sel[0];
      k = sel[1];
      pmask |= 255u << shift;
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  // prefix = the ntop-th largest score; k = how many of the scores equal to it are taken (the lowest blocks)
  const int nw = (nv + 31) / 32, per = (nw + 255) / 256, w0 = lid * per, w1 = min(nw, w0 + per);
  uint eq = 0;
  if (!all)
    for (int b = w0 * 32; b < min(nv, w1 * 32); ++b) eq += su[b] == prefix;
  uint before = work_group_scan_exclusive_add(eq);
#ifdef QSA_LIST
  // (each word's seen tiles as a bit mask, QSA_TPW tiles of QSA_BPT blocks a word, built as the word is: counted by
  //  popcount, written by ctz. Step 2, 2026-12-09: step 1 scanned each tile's blocks twice, and qsa_select took
  //  46 -> 59 ms / 64 tokens on the 125H at 4K with the list; the same list)
#define QSA_BPT (16 / QR)
#define QSA_TPW (32 / QSA_BPT)
  uint tmk[QSA_LW];
  const int pos = pos0 + m, tb = (nv * QR + (nv * QR > pos ? 15 : 0)) / 16;  // (the tail's first tile, see below)
  int cnt = 0;
  for (int jw = 0; jw < w1 - w0; ++jw) {  // (w1 - w0 <= QSA_LW: the host's rule)
    const int w = w0 + jw;
#else
  for (int w = w0; w < w1; ++w) {
#endif
    uint bits = 0;
    for (int j = 0; j < 32; ++j) {
      const int b = w * 32 + j;
      if (b >= nv) break;
      bool take = all;
      if (!all) {
        const uint u = su[b];
        take = u > prefix;
        if (u == prefix) { take = before < k; ++before; }
      }
#ifdef QSA_OWN
      // (the QSA 27B: the query's own block too, when it is complete (its last position is the query); an
      //  incomplete one is the tail block, always seen)
      take = take || b == (pos0 + m) / QR;
#endif
      bits |= (take ? 1u : 0u) << j;
    }
    mask[(size_t)m * qmw + w] = bits;
#ifdef QSA_LIST
    {
      // (a word holds 32 blocks, 32 x QR keys, a multiple of 16: a tile never crosses two threads' words. Bits past
      //  nv are 0, so a tile's blocks past the last whole block add nothing)
      uint t = 0;
#pragma unroll
      for (int q = 0; q < QSA_TPW; ++q) t |= ((bits >> (q * QSA_BPT)) & ((1u << QSA_BPT) - 1u)) != 0u ? 1u << q : 0u;
      // (tiles from tb on: the tail's, each holding a key past the last whole block, listed below. Where the row's
      //  keys end on a block boundary (nv x QR = pos + 1) there is no such key: the last tile's blocks are all in the
      //  mask, so it is listed only if one of them is selected; the qsl check found it listed always, 2026-12-09)
      const int tw = w * QSA_TPW;
      if (tb <= tw) t = 0;
      else if (tb - tw < QSA_TPW) t &= (1u << (tb - tw)) - 1u;
      tmk[jw] = t;
      cnt += popcount(t);
    }
#endif
  }
#ifdef QSA_LIST
  {
    int at = work_group_scan_exclusive_add(cnt);
    const int total = work_group_reduce_add(cnt), ntail = pos / 16 + 1 - tb;
    __global int* row = tl + (size_t)m * tls;
    for (int jw = 0; jw < w1 - w0; ++jw) {
      uint t = tmk[jw];
      const int tw = (w0 + jw) * QSA_TPW;
      while (t) {
        row[1 + at++] = tw + (int)ctz(t);
        t &= t - 1u;
      }
    }
    for (int j = lid; j < ntail; j += 256) row[1 + total + j] = tb + j;
    if (lid == 0) row[0] = total + ntail;
  }
#endif
}


// ---- Flash Next mixers of a single-token pass, fused, with f32 activations (the prompt path quantizes them for the
// int8 GEMMs). Weights in the Q8_0 GPU raw form: superblocks of 8 f16 scales + 256 int8 (272 bytes). HCK = HC * E.
#ifndef HCK
#define HCK 10240
#endif
// The activations in local memory are stored per superblock transposed, element 16 l + j at 16 j + l (HC_XT), so that
// the lanes' reads of one step are consecutive: read as x[16 l + j] all 16 lanes hit the same bank (hc_up1 100 us).
#define HC_XT(k) (((k) & ~255) | (((k) & 15) << 4) | (((k) >> 4) & 15))
// dot of 256 weights (one superblock at p) with x[0..256) (HC_XT layout): lane l takes elements 16 l .. 16 l + 15
// (block l / 2)
inline float q8sb_dot(__global const uchar* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float d = vload_half(lane / 2, (__global const half*)p);
  const uint4 q = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
// q8sb_dot for a superblock holding nv < 256 values (the rest zero padding): lanes past them load nothing (the up
// projection's 320 values in 512; hc_up1 905 -> 843 ms per 96 Flash Next tokens, bit-identical; returning 0 for
// those lanes instead was 731 ms but changed the compiled arithmetic and with it the results)
inline float q8sb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;  // (the same arithmetic for every lane, only the loads predicated)
  const float d = on ? vload_half(lane / 2, (__global const half*)p) : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 16 + 16 * lane)) : (uint4)0;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
// -DHC_Q8S's superblock (HC_SBB above): lane l's scale and its 16 values, each product (s x q) x x in the f32 form's
// order (f32sb_dot), so bit for bit the f32 rows' sum; nv as q8sb_dot_v (nv >= 256: every lane)
inline float q8ssb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id();
  const bool on = 16 * lane < nv;
  const float s = on ? ((__global const float*)p)[lane] : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 64 + 16 * lane)) : (uint4)0;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (s * (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF)) * x[16 * j + lane];
  return acc;
}
inline float q6_0sb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id(), ib = lane >> 1, hi = lane & 1;
  const bool on = 16 * lane < nv;
  const float d = on ? vload_half(ib, (__global const half*)p) : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 16 + 16 * ib)) : (uint4)0;
  const uint qh = on ? ((__global const uint*)(p + 144))[2 * ib + hi] : 0u;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k = j >> 2, m = j & 3;
    const int q6 = (int)(((w[k] >> (8 * m + 4 * hi)) & 0xFu) | (((qh >> (8 * m + 2 * k)) & 0x3u) << 4)) - 32;
    acc += (float)q6 * x[16 * j + lane];
  }
  return d * acc;
}
inline float q5_0xsb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id(), ib = lane >> 1, hi = lane & 1;
  const bool on = 16 * lane < nv;
  const float d = on ? vload_half(ib, (__global const half*)p) : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 16 + 16 * ib)) : (uint4)0;
  const uint qh = on ? ((__global const uint*)(p + 144))[ib] : 0u;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k = j >> 2, m = j & 3;
    const int q5 = (int)(((w[k] >> (8 * m + 4 * hi)) & 0xFu) | (((qh >> (8 * m + 4 * hi + k)) & 1u) << 4)) - 16;
    acc += (float)q5 * x[16 * j + lane];
  }
  return d * acc;
}
inline float q4_0sb_dot_v(__global const uchar* p, __local const float* x, int nv) {
  const int lane = get_sub_group_local_id(), ib = lane >> 1, hi = lane & 1;
  const bool on = 16 * lane < nv;
  const float d = on ? vload_half(ib, (__global const half*)p) : 0.0f;
  const uint4 q = on ? vload4(0, (__global const uint*)(p + 16 + 16 * ib)) : (uint4)0;
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k = j >> 2, m = j & 3;
    const int q4 = (int)((w[k] >> (8 * m + 4 * hi)) & 0xFu) - 8;
    acc += (float)q4 * x[16 * j + lane];
  }
  return d * acc;
}
// Partial sums of lo[n] = W_down[n] . xn over K slice ks (HCK / KS values; n < N: the low-rank and the inject rows),
// xn = per-stream RMS norm of res row r0 times w; part [KS][N]; the streams' 1 / rms to rinv. grid (256 * ceil(N / 16),
// KS), local (256, 1): a sub-group per (row, slice), so enough threads run (one row per sub-group over all of K: 21
// work-groups, 3x slower than the int8 GEMV path).
#ifndef HC_KS
#define HC_KS 8
#endif
#ifndef HC_RT
#define HC_RT 1  // rows (single tokens: 1; the 2-8 rows of a verification pass, each computed as a single token is)
#endif
// -DHC_SHAPE (ARC_HC_FLAT=1, 2026-12-07, opt-in): the mixer's shape as build constants (HC_SE = E, HC_SHC = HC,
// HC_SN = N, and for hc_up1 HC_SKP = KP, HC_SLR = LR; work-groups of 256), so every loop's trip count is known and
// unrolled: a work-item's loads of a step go out together instead of one loop step's at a time. hc_down1 had 8 + 4 + 4
// such steps (the stream's RMS, the slice's activations, the slice's superblocks), each a memory latency on a GPU
// whose many Xe-cores get few work-groups each (136 a launch: a B60's hc_down1 32.7 us for 2.4 MB). The same values
// in the same order: bit for bit. The host passes the same values as the arguments and checks E % 256 == 0
#ifdef HC_SHAPE
#define HC_UNROLL _Pragma("unroll")
#else
#define HC_UNROLL
#endif
// -DHC_CMB (ARC_HC_CFUSE=1, 2026-12-07, opt-in; one row): the combine just before this mixer (hc_combine: res[c E + i]
// += wc out[i], wc = 2 sigmoid(inject[off + c] / HC)) done inside it instead of in a launch of its own. hc_down1
// computes the combined values where it reads the streams (its RMS and its slice), the same expression as
// hc_combine's, and stores the streams' wc in cw; it writes no stream (other work-groups still read the old values).
// hc_up1 reads each (c, i) it gates once, combines it the same way and writes it back: a value has one reader there.
// out is the block output (hco_, which hc_up1 overwrites with the mixed row after its own reads). Bit for bit
#ifdef HC_CMB
#if HC_RT != 1 || defined(HC_RINV) || !defined(HC_SHAPE)
#error "HC_CMB: one row, with HC_SHAPE (hc_up1 keeps the streams' values in registers), not with HC_RINV"
#endif
#define HC_CMB_ARG , __global const float* out, __global const float* inject, int off, __global float* cw
#else
#define HC_CMB_ARG
#endif
// -DHC_TAIL=n0 (ARC_HC_DOWN_WAVE, 2026-12-12; one row, with HC_SHAPE): the rows n0 .. n0 + 15 (the last 16: Qwen4's
// 4 inject rows and their padding, n0 = 256) by sub-group 0 of work-groups 0 .. 15, after its own row, instead of by a
// 17th group a slice: 2,048 sub-groups a launch, not 2,176. Each row's sum is the same: bit for bit
#if defined(HC_TAIL) && (HC_RT != 1 || !defined(HC_SHAPE))
#error "HC_TAIL: one row, with HC_SHAPE"
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_down1(__global const float* res, int r0, __global const float* w, int E, int HC, float eps,
                       __global const uchar* wd, int N, __global float* part, __global float* rinv HC_CMB_ARG) {
#ifdef HC_SHAPE
  E = HC_SE, HC = HC_SHC, N = HC_SN;
  const int ls = 256;
#else
  const int ls = get_local_size(0);
#endif
  __local float xs[HC_RT][HCK / HC_KS];
  __local float rs[HC_RT];
  const int li = get_local_id(0), ks = get_group_id(1), SL = HC * E / HC_KS;
  const int k0 = ks * SL, c = k0 / E;  // (a slice lies in one stream: E is a multiple of SL)
#ifdef HC_CMB
  const float wc = 2.0f / (1.0f + exp(-inject[off + c] / (float)HC));
#define HC_XV(xr, j) ((xr)[j] + wc * out[(j) - c * E])  // (stream c's value j after the combine)
#else
#define HC_XV(xr, j) ((xr)[j])
#endif
#if defined(HC_SHAPE) && HC_RT == 1 && !defined(HC_RINV) && ((HC_SHC * HC_SE) / HC_KS) == HC_SE
  // (when SL == E, e.g. HC_KS=4 on HC=4: each slice is one complete stream, so keep the combined values in registers
  //  across the RMS reduction instead of reading res and out a second time)
  {
    __global const float* xr = res + (size_t)r0 * HC * E;
    float xv[HC_SE / 256];
    float ss = 0.0f;
    HC_UNROLL
    for (int t = 0; t < E / 256; ++t) {
      const int i = li + 256 * t;
      const float v = HC_XV(xr, c * E + i);
      xv[t] = v;
      ss += v * v;
    }
    ss = work_group_reduce_add(ss);
    if (li == 0) rs[0] = rsqrt(ss / E + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rr = rs[0];
    HC_UNROLL
    for (int t = 0; t < E / 256; ++t) {
      const int i = li + 256 * t;
      xs[0][HC_XT(i)] = xv[t] * rr * w[k0 + i];
    }
    if (get_group_id(0) == 0 && li == 0) {
      rinv[c] = rr;
#ifdef HC_CMB
      cw[c] = wc;
#endif
    }
  }
#else
  for (int r = 0; r < HC_RT; ++r) {
#ifdef HC_RINV  // (hc_combine_rms computed them: the same values)
    if (li == 0) rs[r] = rinv[r * HC + c];
#else
    __global const float* xr = res + (size_t)(r0 + r) * HC * E;
    float ss = 0.0f;
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < E / 256; ++t) {
      const int i = li + 256 * t;
#else
    for (int i = li; i < E; i += ls) {
#endif
      const float v = HC_XV(xr, c * E + i);
      ss += v * v;
    }
    ss = work_group_reduce_add(ss);
    if (li == 0) rs[r] = rsqrt(ss / E + eps);
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int r = 0; r < HC_RT; ++r) {
    __global const float* xr = res + (size_t)(r0 + r) * HC * E;
    const float rr = rs[r];
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < SL / 256; ++t) {
      const int i = li + 256 * t;
      xs[r][HC_XT(i)] = HC_XV(xr, k0 + i) * rr * w[k0 + i];
    }
#else
    for (int i = li; i < SL; i += ls) xs[r][HC_XT(i)] = HC_XV(xr, k0 + i) * rr * w[k0 + i];
#endif
#ifndef HC_RINV
    if (get_group_id(0) == 0 && li == 0 && (k0 % E) == 0) {
      rinv[r * HC + c] = rr;
#ifdef HC_CMB
      cw[c] = wc;
#endif
    }
#endif
  }
#endif
#undef HC_XV
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsb = HC * E / 256, s0 = k0 / 256;
#ifdef HC_TAIL
  const int nrow = get_sub_group_id() == 0 && get_group_id(0) < 16 ? 2 : 1;  // (uniform over the sub-group)
  for (int t = 0; t < nrow; ++t) {
  const int n = t ? HC_TAIL + (int)get_group_id(0) : (int)(get_group_id(0) * 16 + get_sub_group_id());
#else
  {
  const int n = get_group_id(0) * 16 + get_sub_group_id();
#endif
  if (n >= N) return;
  float acc[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) acc[r] = 0.0f;
#if defined(HC_TAIL) && !defined(NO_SG8)
  // (32-byte registers, the kinds with 8-lane sub-groups: all four superblocks' loads at once spilled 64 bytes a thread
  //  in the second row's loop on the laptop's driver 9175, the Q8 forms; two at a time, none)
  __attribute__((opencl_unroll_hint(2)))
#elif defined(HC_SHAPE) && ((HC_SHC * HC_SE) / HC_KS) > 1024
  __attribute__((opencl_unroll_hint(4)))
#else
  HC_UNROLL
#endif
  for (int sb = 0; sb < SL / 256; ++sb)
#pragma unroll
    for (int r = 0; r < HC_RT; ++r)
#if defined(HC_F32)
      acc[r] += f32sb_dot((__global const float*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256, 256);
#elif defined(HC_BF16)
      acc[r] += bf16sb_dot((__global const ushort*)wd + ((size_t)n * nsb + s0 + sb) * 256, xs[r] + sb * 256);
#elif defined(HC_Q8S)
      acc[r] += q8ssb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 320, xs[r] + sb * 256, 256);
#elif defined(HC_Q6_0)
      acc[r] += q6_0sb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 208, xs[r] + sb * 256, 256);
#elif defined(HC_Q5_0X)
      acc[r] += q5_0xsb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 176, xs[r] + sb * 256, 256);
#elif defined(HC_Q4_0)
      acc[r] += q4_0sb_dot_v(wd + ((size_t)n * nsb + s0 + sb) * 144, xs[r] + sb * 256, 256);
#else
      acc[r] += q8sb_dot(wd + ((size_t)n * nsb + s0 + sb) * 272, xs[r] + sb * 256);
#endif
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) {
    const float a = sub_group_reduce_add(acc[r]);
    if (get_sub_group_local_id() == 0) part[((size_t)r * HC_KS + ks) * N + n] = a;
  }
  }  // (the sub-group's rows)
}
// mixed[i] = mean over the streams c of xn_c[i] * sigmoid(W_up[c E + i] . silu(lo / HC)), lo = the sum of the partial
// sums (LR values, the rest of the KP-wide input zero). grid (256 * ceil(E / 16)), local (256): a sub-group per i.
// -DHC_UP_FUSEQ=1|2 (ARC_HC_UP_FUSEQ, single token + act32=1): local size 512 (32 sub-groups/WG), each WG produces
// 32*HC_UP_FUSEQ consecutive columns (1 or 2 complete act32 quant blocks) and quantizes them into aq/asc/absum
// (including Q2_AQ residual plane when defined) via SLM + sub-group ops with ZERO global atomics and ZERO inter-WG
// fences, eliminating the separate quant_rows launch bit-for-bit.
#ifdef HC_CMB
#define HC_RES_T __global float*  // (hc_up1 writes the combined streams back)
#else
#define HC_RES_T __global const float*
#endif
#ifdef HC_UP_FUSEQ
#if HC_RT != 1
#error "HC_UP_FUSEQ: single row only"
#endif
#define HC_UP_CPS HC_UP_FUSEQ
#define HC_UP_LS 512
#else
#define HC_UP_CPS 1
#define HC_UP_LS 256
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_up1(HC_RES_T res, int r0, __global const float* w, __global const float* rinv,
                     __global const float* part, int N, __global float* lo, int LR, int KP, int E, int HC,
                     __global const uchar* wu, __global float* mixed
#ifdef HC_CMB
                     , __global const float* cw
#endif
#ifdef HC_UP_FUSEQ
                     , __global char* aq, __global float* asc, __global ushort* absum, int M
#endif
                     ) {
#ifdef HC_SHAPE
  E = HC_SE, HC = HC_SHC, N = HC_SN, KP = HC_SKP, LR = HC_SLR;
#endif
  __local float xs[HC_RT][1024];
#ifdef HC_UP_FUSEQ
  __local float lmix[32 * HC_UP_CPS];
#endif
  const int li = get_local_id(0);
  // (k up to N too: Qwen4's inject logits, rows 256..259, lie past its padded low rank KP = 256; Flash Next's N 336 is
  //  within its KP 512, so its loop is the same as before)
  for (int r = 0; r < HC_RT; ++r)
#ifdef HC_SHAPE
    HC_UNROLL
    for (int t = 0; t < (max(KP, N) + HC_UP_LS - 1) / HC_UP_LS; ++t) {
      const int k = li + HC_UP_LS * t;
      if (k >= max(KP, N)) break;
#else
    for (int k = li; k < max(KP, N); k += get_local_size(0)) {
#endif
      float v = 0.0f;
      if (k < N)
        for (int q = 0; q < HC_KS; ++q) v += part[((size_t)r * HC_KS + q) * N + k];
      if (get_group_id(0) == 0 && k < N) lo[(size_t)r * N + k] = v;  // (the inject logits for hc_combine)
      if (k < KP) {
        v = k < LR ? v / (float)HC : 0.0f;
        xs[r][HC_XT(k)] = v / (1.0f + exp(-v));
      }
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsb = KP / 256;
#ifdef HC_UP_FUSEQ
  for (int cp = 0; cp < HC_UP_CPS; ++cp) {
  const int i = get_group_id(0) * (32 * HC_UP_CPS) + cp * 32 + get_sub_group_id();
  if (i < E) {
#else
  {
  const int i = get_group_id(0) * 16 + get_sub_group_id();
  if (i >= E) return;
#endif
  float m[HC_RT];
#pragma unroll
  for (int r = 0; r < HC_RT; ++r) m[r] = 0.0f;
  // (one superblock's dot of stream row n with xs[r], by the weights' type)
#if defined(HC_F32)
#define HC_UP_DOT(n, sb, r) f32sb_dot((__global const float*)wu + ((size_t)(n) * nsb + (sb)) * 256, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_BF16)
#define HC_UP_DOT(n, sb, r) bf16sb_dot_v((__global const ushort*)wu + ((size_t)(n) * nsb + (sb)) * 256, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q8S)
#define HC_UP_DOT(n, sb, r) q8ssb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 320, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q6_0)
#define HC_UP_DOT(n, sb, r) q6_0sb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 208, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q5_0X)
#define HC_UP_DOT(n, sb, r) q5_0xsb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 176, xs[r] + (sb) * 256, LR - (sb) * 256)
#elif defined(HC_Q4_0)
#define HC_UP_DOT(n, sb, r) q4_0sb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 144, xs[r] + (sb) * 256, LR - (sb) * 256)
#else
#define HC_UP_DOT(n, sb, r) q8sb_dot_v(wu + ((size_t)(n) * nsb + (sb)) * 272, xs[r] + (sb) * 256, LR - (sb) * 256)
#endif
  // (the gate's operands: the stream value (combined first with -DHC_CMB, and written back), its 1 / rms and the norm
  //  weight. -DHC_SHAPE loads them for every stream before the dots, so their loads overlap the weights'; the same
  //  values either way)
#ifdef HC_CMB
  const float ocm = mixed[i];  // (the block output, read before this sub-group writes its mixed value there)
#define HC_GX(n, c, r) (res[(size_t)(r0 + (r)) * HC * E + (n)] + cw[c] * ocm)
#else
#define HC_GX(n, c, r) (res[(size_t)(r0 + (r)) * HC * E + (n)])
#endif
  // (one row only: with the 2-8 rows of a verification pass these HC x rows values, the streams' loop unrolled with
  //  them, spilled on mtl: 320 bytes a thread at 4 rows, 3,936 at 8; and the rest of the shape still spilled there,
  //  so the host builds hc_up1 with -DHC_SHAPE for one row only)
#if defined(HC_SHAPE) && HC_RT == 1
#define HC_GPRE 1
#define HC_UNROLL1 HC_UNROLL
#else
#define HC_UNROLL1
#endif
#ifdef HC_GPRE
  float gx[HC_SHC][HC_RT], gr[HC_SHC][HC_RT], gw[HC_SHC];
  HC_UNROLL
  for (int c = 0; c < HC_SHC; ++c) {
    gw[c] = w[c * E + i];
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) gx[c][r] = HC_GX(c * E + i, c, r), gr[c][r] = rinv[r * HC + c];
  }
#define HC_GATE(n, c, r, g) (gx[c][r] * gr[c][r] * gw[c] / (1.0f + exp(-(g))))
#else
#define HC_GATE(n, c, r, g) (HC_GX(n, c, r) * rinv[(r) * HC + (c)] * w[n] / (1.0f + exp(-(g))))
#endif
#ifdef HC_CMB
  if (get_sub_group_local_id() == 0) {  // (the combined streams: this sub-group is their one reader and writer)
    HC_UNROLL
    for (int c = 0; c < HC_SHC; ++c) res[(size_t)r0 * HC * E + c * E + i] = gx[c][0];
  }
#endif
#ifdef HC_UPN
  // -DHC_UPN=HC (2026-12-07): every stream's dot first, then the reductions and gates in the same order: the loads of
  // all HC rows in flight at once instead of one row per reduction (the same sums: bit for bit)
  float acc_c[HC_UPN][HC_RT];
#pragma unroll
  for (int c = 0; c < HC_UPN; ++c) {
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) acc_c[c][r] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb)
#pragma unroll
      for (int r = 0; r < HC_RT; ++r) acc_c[c][r] += HC_UP_DOT(c * E + i, sb, r);
  }
#pragma unroll
  for (int c = 0; c < HC_UPN; ++c) {
    const int n = c * E + i;
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) {
      const float g = sub_group_reduce_add(acc_c[c][r]);
      m[r] += HC_GATE(n, c, r, g);
    }
  }
#else
  HC_UNROLL1
  for (int c = 0; c < HC; ++c) {
    const int n = c * E + i;
    float acc[HC_RT];
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) acc[r] = 0.0f;
    HC_UNROLL1
    for (int sb = 0; sb < nsb; ++sb)
#pragma unroll
      for (int r = 0; r < HC_RT; ++r) acc[r] += HC_UP_DOT(n, sb, r);
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) {
      const float g = sub_group_reduce_add(acc[r]);
      m[r] += HC_GATE(n, c, r, g);
    }
  }
#endif
#undef HC_UP_DOT
#undef HC_GATE
#undef HC_GX
#undef HC_UNROLL1
#ifdef HC_GPRE
#undef HC_GPRE
#endif
  if (get_sub_group_local_id() == 0) {
#ifdef HC_UP_FUSEQ
    const float val = m[0] / (float)HC;
    mixed[i] = val;
    lmix[cp * 32 + get_sub_group_id()] = val;
#else
#pragma unroll
    for (int r = 0; r < HC_RT; ++r) mixed[(size_t)r * E + i] = m[r] / (float)HC;
#endif
  }
#ifdef HC_UP_FUSEQ
  } else if (get_sub_group_local_id() == 0) {
    lmix[cp * 32 + get_sub_group_id()] = 0.0f;
  }
#endif
  }
#ifdef HC_UP_FUSEQ
  barrier(CLK_LOCAL_MEM_FENCE);
  {
    const int sg = get_sub_group_id();
    if (sg < HC_UP_CPS) {
      const int lane = get_sub_group_local_id();
      const int blk = get_group_id(0) * HC_UP_CPS + sg;
      const int off = sg * 32;
      const float v0 = lmix[off + lane];
      const float v1 = lmix[off + 16 + lane];
      const float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
      const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
      const int q0 = convert_int_rte(v0 * inv);
      const int q1 = convert_int_rte(v1 * inv);
      const int sum0 = sub_group_reduce_add(q0);
      const int sum1 = sub_group_reduce_add(q1);
      const int b = (lane & 3) * 4;
      const uint p0 = (uint)(intel_sub_group_shuffle(q0, b + 0) & 0xFF) |
                      ((uint)(intel_sub_group_shuffle(q0, b + 1) & 0xFF) << 8) |
                      ((uint)(intel_sub_group_shuffle(q0, b + 2) & 0xFF) << 16) |
                      ((uint)(intel_sub_group_shuffle(q0, b + 3) & 0xFF) << 24);
      const uint p1 = (uint)(intel_sub_group_shuffle(q1, b + 0) & 0xFF) |
                      ((uint)(intel_sub_group_shuffle(q1, b + 1) & 0xFF) << 8) |
                      ((uint)(intel_sub_group_shuffle(q1, b + 2) & 0xFF) << 16) |
                      ((uint)(intel_sub_group_shuffle(q1, b + 3) & 0xFF) << 24);
      if (lane < 8) ((__global uint*)(aq + (size_t)blk * 32))[lane] = lane < 4 ? p0 : p1;
#ifdef H8F
      ((__global float*)(aq + H8F))[(size_t)blk * 32 + lane] = v0;
      ((__global float*)(aq + H8F))[(size_t)blk * 32 + 16 + lane] = v1;
#endif
      if (lane == 0) {
        absum[((size_t)blk * 2) * M] = (ushort)(short)sum0;
        absum[((size_t)blk * 2 + 1) * M] = (ushort)(short)sum1;
        asc[(size_t)blk * M] = amax / 127.0f;
      }
#ifdef Q2_AQ
      {
        const float rv0 = v0 - (float)q0 * (amax / 127.0f);
        const float rv1 = v1 - (float)q1 * (amax / 127.0f);
        const float rmax = sub_group_reduce_max(fmax(fabs(rv0), fabs(rv1)));
        const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        const int rq0 = convert_int_rte(rv0 * rinv);
        const int rq1 = convert_int_rte(rv1 * rinv);
        const int rsum0 = sub_group_reduce_add(rq0);
        const int rsum1 = sub_group_reduce_add(rq1);
        const uint rp0 = (uint)(intel_sub_group_shuffle(rq0, b + 0) & 0xFF) |
                         ((uint)(intel_sub_group_shuffle(rq0, b + 1) & 0xFF) << 8) |
                         ((uint)(intel_sub_group_shuffle(rq0, b + 2) & 0xFF) << 16) |
                         ((uint)(intel_sub_group_shuffle(rq0, b + 3) & 0xFF) << 24);
        const uint rp1 = (uint)(intel_sub_group_shuffle(rq1, b + 0) & 0xFF) |
                         ((uint)(intel_sub_group_shuffle(rq1, b + 1) & 0xFF) << 8) |
                         ((uint)(intel_sub_group_shuffle(rq1, b + 2) & 0xFF) << 16) |
                         ((uint)(intel_sub_group_shuffle(rq1, b + 3) & 0xFF) << 24);
        if (lane < 8) ((__global uint*)(aq + Q2_AQ + (size_t)blk * 32))[lane] = lane < 4 ? rp0 : rp1;
        if (lane == 0) {
          absum[Q2_AB + ((size_t)blk * 2) * M] = (ushort)(short)rsum0;
          absum[Q2_AB + ((size_t)blk * 2 + 1) * M] = (ushort)(short)rsum1;
          asc[Q2_SC + (size_t)blk * M] = rmax / 127.0f;
        }
      }
#endif
    }
  }
#endif
}
#undef HC_UP_CPS
#undef HC_UP_LS

// Spec 0004 Wave 1: BF16 XMX router GEMM and QSA score kernels (BMG-G21 / 16-lane XMX).
#if defined(ROUTER_XMX) || defined(QSA_XMX)
static inline ushort ov_f32_bf16_rte(float x) {
  uint u = as_uint(x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (ushort)(u >> 16);
}
#endif

#ifdef ROUTER_XMX
// Wx layout: [NR/16][K/16][u=0..7][lane=0..15] where u packs k=(2*u, 2*u+1) as BF16 in lower/upper 16 bits.
// Work-group: local (128, 1) = 8 sub-groups (2 along M x 4 along N), 16 tokens x 128 outputs per WG.
// grid: (128 * ceil(N / 128), ceil(M / 16))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_router_xmx(__global const float* x, int ld_in, int K, __global const uint* wx, int N,
                              __global float* C, int ldc, int M) {
  const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
  const int sg_m = sg >> 2, sg_n = sg & 3;
  const int m0 = (int)get_group_id(1) * 16 + sg_m * 8;
  const int nb0 = (int)get_group_id(0) * 8 + sg_n * 2;
  const int nb1 = nb0 + 1;
  const int nkb = K >> 4;
  __local ushort xs[2][16][18];
  float8 acc0 = (float8)0.0f, acc1 = (float8)0.0f;
  const int gr = (int)get_group_id(1) * 16 + (lid >> 3);
  const int ks = (lid & 7) << 2;
  const int slot = ks >> 4, kloc = ks & 15;
  const bool row_ok = gr < M;
  const bool n0_ok = (nb0 * 16) < N, n1_ok = (nb1 * 16) < N;
  for (int kb = 0; kb < nkb; kb += 2) {
    float4 xf = row_ok ? vload4(0, x + (size_t)gr * ld_in + kb * 16 + ks) : (float4)0.0f;
    xs[slot][lid >> 3][kloc + 0] = ov_f32_bf16_rte(xf.s0);
    xs[slot][lid >> 3][kloc + 1] = ov_f32_bf16_rte(xf.s1);
    xs[slot][lid >> 3][kloc + 2] = ov_f32_bf16_rte(xf.s2);
    xs[slot][lid >> 3][kloc + 3] = ov_f32_bf16_rte(xf.s3);
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      __local const ushort* xp = &xs[sub][sg_m * 8][lane];
      const short8 a = as_short8((ushort8)(xp[0 * 18], xp[1 * 18], xp[2 * 18], xp[3 * 18],
                                           xp[4 * 18], xp[5 * 18], xp[6 * 18], xp[7 * 18]));
      if (n0_ok) {
        const int8 b0 = as_int8(intel_sub_group_block_read8(wx + ((size_t)nb0 * nkb + kb + sub) * 128));
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc0);
      }
      if (n1_ok) {
        const int8 b1 = as_int8(intel_sub_group_block_read8(wx + ((size_t)nb1 * nkb + kb + sub) * 128));
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc1);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const int n0 = nb0 * 16 + lane, n1 = nb1 * 16 + lane;
#define RX_ST(r, comp) \
  if (m0 + (r) < M) { \
    __global float* dst = C + (size_t)(m0 + (r)) * ldc; \
    if (n0 < N) dst[n0] = acc0.comp; \
    if (n1 < N) dst[n1] = acc1.comp; \
  }
  RX_ST(0, s0) RX_ST(1, s1) RX_ST(2, s2) RX_ST(3, s3)
  RX_ST(4, s4) RX_ST(5, s5) RX_ST(6, s6) RX_ST(7, s7)
#undef RX_ST
}
#endif

#ifdef QSA_XMX
#if QH == 4 && QD == 128
// 32 query rows (4 sub-groups x 8 rows) x 64 key blocks (4 tiles x 16) per WG.
// grid: (64 * ceil(lds / 64), ceil(R / 32)), local: (64, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qsa_score_xmx(__global const float* qx, __global const float* pk, int r0, int pos0, int R,
                            __global float* sc, int lds
#ifdef KV_PAGED
                            , __global const int* ptab
#endif
                            ) {
  const int lid = get_local_id(0), sg = lid >> 4, lane = lid & 15;
  const int wg_row0 = (int)get_group_id(1) * 32;
  const int i0 = wg_row0 + sg * 8;
  short8 qa[4][8];
#pragma unroll
  for (int hh = 0; hh < 4; ++hh) {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ushort v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int row = i0 + r;
        const float val = row < R ? qx[((size_t)(r0 + row) * 4 + hh) * 128 + kb * 16 + lane] : 0.0f;
        v[r] = ov_f32_bf16_rte(val);
      }
      qa[hh][kb] = as_short8((ushort8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]));
    }
  }
  const int max_row = min(R - 1, wg_row0 + 31);
  const int max_nv = (pos0 + r0 + max_row + 1) / QR;
  const float scale = rsqrt(128.0f);
  __local uint pb[8][8][16];
  for (int bt = 0; bt < 4; ++bt) {
    const int b0 = (int)get_group_id(0) * 64 + bt * 16;
    if (b0 >= lds) break;
    const int b = b0 + lane;
    if (b0 >= max_nv) {
      if (b < lds) {
        for (int r = 0; r < 8; ++r)
          if (i0 + r < R) sc[(size_t)(i0 + r) * lds + b] = -1.0f;
      }
      continue;
    }
    for (int t = 0; t < 4; ++t) {
      const int kl = 4 * t + sg;
      const int gk = QSA_BLK_IX(min(b0 + kl, lds - 1));
      __global const float* kp = pk + (size_t)gk * 128 + lane * 8;
      const float4 f0 = vload4(0, kp);
      const float4 f1 = vload4(1, kp);
      const int kb = lane >> 1;
      const int u0 = (lane & 1) * 4;
      pb[kb][u0 + 0][kl] = (uint)ov_f32_bf16_rte(f0.s0) | ((uint)ov_f32_bf16_rte(f0.s1) << 16);
      pb[kb][u0 + 1][kl] = (uint)ov_f32_bf16_rte(f0.s2) | ((uint)ov_f32_bf16_rte(f0.s3) << 16);
      pb[kb][u0 + 2][kl] = (uint)ov_f32_bf16_rte(f1.s0) | ((uint)ov_f32_bf16_rte(f1.s1) << 16);
      pb[kb][u0 + 3][kl] = (uint)ov_f32_bf16_rte(f1.s2) | ((uint)ov_f32_bf16_rte(f1.s3) << 16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 d0 = (float8)0.0f, d1 = (float8)0.0f, d2 = (float8)0.0f, d3 = (float8)0.0f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int8 B = as_int8(intel_sub_group_block_read8(&pb[kb][0][0]));
      d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[0][kb], B, d0);
      d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[1][kb], B, d1);
      d2 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[2][kb], B, d2);
      d3 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[3][kb], B, d3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < lds) {
#define QSA_WR(r, comp) \
      if (i0 + (r) < R) { \
        const int nv = (pos0 + r0 + i0 + (r) + 1) / QR; \
        sc[(size_t)(i0 + (r)) * lds + b] = b < nv ? scale * (fmax(d0.comp, 0.0f) + fmax(d1.comp, 0.0f) + \
                                                             fmax(d2.comp, 0.0f) + fmax(d3.comp, 0.0f)) : -1.0f; \
      }
      QSA_WR(0, s0) QSA_WR(1, s1) QSA_WR(2, s2) QSA_WR(3, s3)
      QSA_WR(4, s4) QSA_WR(5, s5) QSA_WR(6, s6) QSA_WR(7, s7)
#undef QSA_WR
    }
  }
}
#endif
#endif

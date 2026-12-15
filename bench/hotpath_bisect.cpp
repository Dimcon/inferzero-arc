// Fast-loop (<10s) isolated hot-path bisection micro-benchmark for Qwen4-35B-A3B (qwen4exp).
// Reads only blk.0 MoE tensors + architecture metadata from GGUF (no full 34 GiB load).
// usage: hotpath_bisect <model.gguf> [--T 4096] [--rg-tm 16] [--grf 256] [--iters 10]
#include "../src/clrt.h"
#include "../src/quants.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void set_args_impl(cl_kernel, int) {}
template <typename T, typename... Rest>
static void set_args_impl(cl_kernel k, int idx, const T& v, const Rest&... rest) {
  CL_CHECK(clSetKernelArg(k, idx, sizeof(T), &v));
  set_args_impl(k, idx + 1, rest...);
}
template <typename... Args>
static void set_args(cl_kernel k, int idx, const Args&... args) {
  set_args_impl(k, idx, args...);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: hotpath_bisect <model.gguf> [--T 4096] [--rg-tm 16] [--grf 256] [--iters 10]\n");
    return 1;
  }
  const std::string model = argv[1];
  int T = 4096, rg_tm = 16, grf = 256, iters = 10;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--T") && i + 1 < argc) T = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--rg-tm") && i + 1 < argc) rg_tm = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--grf") && i + 1 < argc) grf = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  GgufFile g(model);
  const std::string arch = g.get_str("general.architecture");
  const int NE = (int)g.get_int(arch + ".expert_count", 256);
  const int NU = (int)g.get_int(arch + ".expert_used_count", 8);
  const int NL = (int)g.get_int(arch + ".block_count", 41) - (int)g.get_int(arch + ".nextn_predict_layers", 1);
  const GgufTensor* tg = g.find("blk.0.ffn_gate_exps.weight");
  const GgufTensor* tu = g.find("blk.0.ffn_up_exps.weight");
  const GgufTensor* td = g.find("blk.0.ffn_down_exps.weight");
  if (!tg || !tu || !td) {
    fprintf(stderr, "missing blk.0 expert tensors\n");
    return 1;
  }
  const int F = (int)tg->dims[1], E = (int)tg->dims[0], Fp = padded_k(F);
  const int Mp = (T + 127) / 128 * 128;

  ClRt cl;
  if (!cl.init()) return 1;

  auto upload_ex = [&](const GgufTensor& t, int N, int K0) {
    const int K = padded_k(K0);
    int blk = 0, bytes = 0;
    ggml_block_info(t.type, blk, bytes);
    const size_t rows = (size_t)N * NE, rb0 = (size_t)K0 / blk * bytes, rbp = (size_t)K / blk * bytes;
    std::vector<uint8_t> src(rows * rbp);
    if (K != K0) pad_small_block_rows(t.type, t.data, (int)rows, K0, src.data());
    else memcpy(src.data(), t.data, rows * rb0);
    const size_t bb = gguf_sb_bytes(t.type), bp = raw_padded_sb_bytes(t.type), nsb = rows * (K / 256);
    std::vector<uint8_t> pad(nsb * bp + 65536, 0);
    for (size_t i = 0; i < nsb; ++i) gpu_raw_sb(t.type, src.data() + i * bb, &pad[i * bp]);
    return cl.buffer(CL_MEM_READ_ONLY, pad.size(), pad.data());
  };

  cl_mem d_g = upload_ex(*tg, F, E);
  cl_mem d_u = upload_ex(*tu, F, E);
  cl_mem d_d = upload_ex(*td, E, Fp);

  const int nslots = T * NU;
  std::mt19937 rng(42);
  std::vector<int> tiles_h(1 + 3 * nslots, 0), tstart_h(NE + 1, 0), stok_h(nslots, 0);
  std::vector<float> swt_h(nslots, 0.125f);
  {
    std::vector<std::vector<int>> ex_toks(NE);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int t = 0; t < T; ++t) {
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int k = 0; k < NU; ++k) ex_toks[perm[k]].push_back(t);
    }
    int nt = 0, cur = 0;
    for (int e = 0; e < NE; ++e) {
      tstart_h[e] = nt;
      const auto& v = ex_toks[e];
      for (size_t i = 0; i < v.size(); i += (size_t)rg_tm) {
        int nr = (int)std::min((size_t)rg_tm, v.size() - i);
        tiles_h[1 + 3 * nt] = e;
        tiles_h[2 + 3 * nt] = cur;
        tiles_h[3 + 3 * nt] = nr;
        for (int j = 0; j < nr; ++j) stok_h[cur + j] = v[i + j];
        cur += nr;
        ++nt;
      }
    }
    tstart_h[NE] = nt;
    tiles_h[0] = nt;
  }

  auto tabs = build_iq_tables();
  cl_mem d_tabs = cl.buffer(CL_MEM_READ_ONLY, tabs.size() * 4, tabs.data());
  cl_mem d_tiles = cl.buffer(CL_MEM_READ_ONLY, tiles_h.size() * 4, tiles_h.data());
  cl_mem d_tstart = cl.buffer(CL_MEM_READ_ONLY, tstart_h.size() * 4, tstart_h.data());
  cl_mem d_stok = cl.buffer(CL_MEM_READ_ONLY, stok_h.size() * 4, stok_h.data());
  cl_mem d_swt = cl.buffer(CL_MEM_READ_ONLY, swt_h.size() * 4, swt_h.data());

  std::vector<int8_t> aq_h((size_t)Mp * E, 17);
  std::vector<float> asc_h((size_t)(E / 32) * Mp, 0.01f);
  std::vector<int8_t> hq_h((size_t)nslots * Fp, 17);
  std::vector<float> hsc_h((size_t)(Fp / 32) * nslots, 0.01f);
  cl_mem d_aq = cl.buffer(CL_MEM_READ_ONLY, aq_h.size(), aq_h.data());
  cl_mem d_asc = cl.buffer(CL_MEM_READ_ONLY, asc_h.size() * 4, asc_h.data());
  cl_mem d_hq = cl.buffer(CL_MEM_READ_ONLY, hq_h.size(), hq_h.data());
  cl_mem d_hsc = cl.buffer(CL_MEM_READ_ONLY, hsc_h.size() * 4, hsc_h.data());
  cl_mem d_mh = cl.buffer(CL_MEM_READ_WRITE, (size_t)nslots * Fp * 4);
  cl_mem d_my = cl.buffer(CL_MEM_READ_WRITE, (size_t)nslots * E * 4);

  const std::string dec_src = read_file("zero/kernels/decode.cl") + read_file("zero/kernels/decode_moe.cl");
  auto build_rg = [&](uint32_t qt) {
    std::string opts = "-cl-std=CL3.0 -cl-mad-enable -DMOE_RG -DQT=" + std::to_string(qt) +
                       " -DRG_XMX -DRG_TM=" + std::to_string(rg_tm);
    if (grf == 256) opts += " -cl-intel-256-GRF-per-thread";
    return cl.kernel(cl.build(dec_src, opts), "moe_rg");
  };
  cl_kernel k_rg_gu = build_rg(tg->type);
  cl_kernel k_rg_dn = build_rg(td->type);
  const int nt = tiles_h[0];
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

  auto time_rg = [&](cl_kernel k, cl_mem w, int N, int K, cl_mem a, cl_mem asc, cl_mem c, int M, int ldc, int acc,
                     int um, int us, int kv) -> std::pair<double, double> {
    int ne = NE;
    set_args(k, 0, w, N, K, d_tabs, a, asc, c, M, ldc, acc, d_tiles, d_tstart, ne, d_stok, um, d_swt, us, kv);
    size_t gws[2] = {(size_t)N, (size_t)nt}, lws[2] = {16, 1};
    // warmup
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    clFinish(cl.queue);
    double sum_gpu = 0.0;
    const auto w0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      cl_event ev = nullptr;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, &ev));
      clFinish(cl.queue);
      sum_gpu += ClRt::event_ms(ev);
      clReleaseEvent(ev);
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() / iters;
    return {wall_ms, sum_gpu / iters};
  };

  auto [gu_w, gu_g] = time_rg(k_rg_gu, d_g, F, E, d_aq, d_asc, d_mh, Mp, Fp, 0, 1, 0, E);
  auto [up_w, up_g] = time_rg(k_rg_gu, d_u, F, E, d_aq, d_asc, d_mh, Mp, Fp, 2, 1, 0, E);
  auto [dn_w, dn_g] = time_rg(k_rg_dn, d_d, E, Fp, d_hq, d_hsc, d_my, nslots, E, 0, 0, 1, F);

  // 2-pass equivalent per layer (Q4_K / Q5_K runs 2 passes in precise mode -> 2x each!)
  const double flops_gu = 2.0 * nslots * F * E;
  const double flops_dn = 2.0 * nslots * E * Fp;
  const double layer_2p_gpu = 2.0 * (gu_g + up_g + dn_g);
  const double proj_40l_ms = NL * layer_2p_gpu;

  printf("HOTPATH_BISECT {\"load_ms\":%.1f,\"T\":%d,\"rg_tm\":%d,\"grf\":%d,\"tiles\":%d,"
         "\"gate_wall_ms\":%.3f,\"gate_gpu_ms\":%.3f,\"gate_tops\":%.2f,"
         "\"up_wall_ms\":%.3f,\"up_gpu_ms\":%.3f,\"up_tops\":%.2f,"
         "\"down_wall_ms\":%.3f,\"down_gpu_ms\":%.3f,\"down_tops\":%.2f,"
         "\"layer_2p_gpu_ms\":%.3f,\"proj_%dl_ms\":%.1f,\"proj_moe_only_pp_tok_s\":%.1f,"
         "\"spill_gu\":%zu,\"spill_dn\":%zu}\n",
         load_ms, T, rg_tm, grf, nt,
         gu_w, gu_g, flops_gu / (gu_g * 1e9),
         up_w, up_g, flops_gu / (up_g * 1e9),
         dn_w, dn_g, flops_dn / (dn_g * 1e9),
         layer_2p_gpu, NL, proj_40l_ms, T / proj_40l_ms * 1000.0,
         cl.spill_bytes(k_rg_gu), cl.spill_bytes(k_rg_dn));
  return 0;
}

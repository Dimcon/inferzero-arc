// Spec 0004 REQ-2: Role-aware dense weight compression, strict|relaxed presets, and versioned disk sidecar cache.
// Included inside class Engine (zero/engine.h) right before engine_load.h.
#pragma once

struct DenseCompressCfg {
  bool initialized = false;
  bool enabled = false;
  std::string accuracy = "strict";
  uint32_t qkvz = GGML_Q5_0X;
  uint32_t ssm = GGML_Q5_0X;
  uint32_t sh = GGML_Q5_0X;
  uint32_t hc = GGML_Q6_0;
  uint32_t head = 0;  // 0 = keep original type
};

struct DenseCacheHdr {
  char magic[8];
  uint32_t version;
  uint32_t complete;
  uint64_t fingerprint;
  uint64_t table_off;
  uint32_t n_entries;
  uint32_t reserved;
};

struct DenseCacheEntry {
  std::string name;
  uint32_t type = 0;
  int32_t N = 0;
  int32_t K = 0;
  uint64_t off = 0;
  uint64_t nbytes = 0;
};

mutable DenseCompressCfg dense_cfg_;
FILE* dense_read_fp_ = nullptr;
FILE* dense_write_fp_ = nullptr;
bool dense_write_err_ = false;
std::string dense_cache_path_, dense_tmp_path_, dense_cache_status_;
uint64_t dense_write_off_ = 0, dense_write_fp_hash_ = 0;
std::unordered_map<std::string, DenseCacheEntry> dense_hit_map_;
std::vector<DenseCacheEntry> dense_write_entries_;
int dense_stat_tensors_ = 0;
uint64_t dense_stat_orig_b_ = 0, dense_stat_cmp_b_ = 0;

static bool dense_parse_qtype(const char* val, uint32_t& out) {
  if (!val || !*val) return false;
  std::string s(val);
  for (char& c : s) c = (char)std::tolower((unsigned char)c);
  if (s == "orig" || s == "keep" || s == "none") { out = 0; return true; }
  if (s == "q8_0" || s == "q8") { out = GGML_Q8_0; return true; }
  if (s == "q6_0" || s == "q6") { out = GGML_Q6_0; return true; }
  if (s == "q5_0x" || s == "q5_0" || s == "q5") { out = GGML_Q5_0X; return true; }
  if (s == "q4_0" || s == "q4") { out = GGML_Q4_0; return true; }
  throw std::runtime_error(std::string("ARC_DENSE_*: unsupported target type '") + val + "' (expected orig, q8_0, q6_0, q5_0x, q4_0)");
}

const DenseCompressCfg& dense_cfg() const {
  if (dense_cfg_.initialized) return dense_cfg_;
  DenseCompressCfg& c = dense_cfg_;
  c.initialized = true;
  const char* en_e = getenv("ARC_DENSE_COMPRESS");
  const bool on_e = en_e ? (atoi(en_e) != 0) : zrt::bmg_g21();
  c.enabled = on_e && !opt.no_weights;
  if (!c.enabled) return c;
  std::string acc = !opt.accuracy.empty() ? opt.accuracy : (getenv("ARC_ACCURACY") ? getenv("ARC_ACCURACY") : "strict");
  for (char& ch : acc) ch = (char)std::tolower((unsigned char)ch);
  if (acc != "strict" && acc != "relaxed")
    throw std::runtime_error("accuracy mode must be 'strict' or 'relaxed' (got '" + acc + "')");
  c.accuracy = acc;
  if (acc == "strict") {
    c.qkvz = GGML_Q5_0X;
    c.ssm = GGML_Q5_0X;
    c.sh = GGML_Q5_0X;
    c.hc = GGML_Q6_0;
    c.head = 0;
  } else {
    c.qkvz = GGML_Q4_0;
    c.ssm = GGML_Q4_0;
    c.sh = GGML_Q4_0;
    c.hc = GGML_Q5_0X;
    c.head = GGML_Q4_0;
  }
  dense_parse_qtype(getenv("ARC_DENSE_QKVZ"), c.qkvz);
  dense_parse_qtype(getenv("ARC_DENSE_SSM"), c.ssm);
  dense_parse_qtype(getenv("ARC_DENSE_SH"), c.sh);
  dense_parse_qtype(getenv("ARC_DENSE_HC"), c.hc);
  dense_parse_qtype(getenv("ARC_DENSE_HEAD"), c.head);
  return c;
}

static const char* dense_role_of(const std::string& name) {
  if (name == "output.weight") return "head";
  // Never compress MTP-only adapter/head weights, router, DeltaNet gates/state/conv, PLE, embeddings, or norms.
  if (name.find("nextn.") != std::string::npos || name.find("ffn_gate_inp.") != std::string::npos ||
      name.find("ssm_alpha.") != std::string::npos || name.find("ssm_beta.") != std::string::npos ||
      name.find("ssm_conv1d") != std::string::npos || name.find("ssm_a") != std::string::npos ||
      name.find("ssm_dt") != std::string::npos || name.find("ple_") != std::string::npos ||
      name.find("per_layer") != std::string::npos || name.find("token_embd.") != std::string::npos ||
      name.find("_norm") != std::string::npos)
    return nullptr;
  if (name.find("hc_") != std::string::npos || name.find("_inject.weight") != std::string::npos) return "hc";
  if (name.find("ffn_gate_shexp.") != std::string::npos || name.find("ffn_up_shexp.") != std::string::npos ||
      name.find("ffn_down_shexp.") != std::string::npos)
    return "sh";
  if (name.find("ssm_out.") != std::string::npos) return "ssm";
  if (name.find("attn_qkv.") != std::string::npos || name.find("attn_gate.") != std::string::npos ||
      name.find("attn_q.") != std::string::npos || name.find("attn_k.") != std::string::npos ||
      name.find("attn_v.") != std::string::npos || name.find("attn_output.") != std::string::npos)
    return "qkvz";
  return nullptr;
}

// Bits/weight ranking to prevent accidentally widening an already narrow/equal weight format.
// Exception: K-quants Q5_K/Q6_K (and Q4_K -> Q4_0) are replaced by native SWAR per-32 types of equal/lower width.
static bool dense_should_convert(uint32_t orig, uint32_t target) {
  if (target == 0 || orig == target) return false;
  const bool orig_ok = is_w8_type(orig) || orig == GGML_F32 || orig == GGML_F16 || orig == GGML_BF16;
  if (!orig_ok) return false;
  auto bpw = [](uint32_t t) -> int {
    switch (t) {
      case GGML_F32: return 3200;
      case GGML_F16: case GGML_BF16: return 1600;
      case GGML_Q8_1: return 900;
      case GGML_Q8_0: return 850;
      case GGML_Q6_K: return 656;
      case GGML_Q6_0: return 650;
      case GGML_Q5_K: case GGML_Q5_0: case GGML_Q5_1: case GGML_Q5_0X: return 550;
      case GGML_Q4_K: case GGML_Q4_0: case GGML_Q4_1: return 450;
      case GGML_IQ4_NL: return 450;
      case GGML_IQ4_XS: return 425;
      default: return 350;  // Q2_K, Q3_K, IQ1..IQ3, MXFP4, NVFP4
    }
  };
  const int ob = bpw(orig), tb = bpw(target);
  if (ob < tb) return false;
  if (orig == GGML_Q4_0 || orig == GGML_IQ4_NL || orig == GGML_IQ4_XS) return false;
  if (orig == GGML_Q4_K && target != GGML_Q4_0) return false;
  return true;
}

uint32_t dense_target_type(const std::string& name, uint32_t orig_type, const char** out_role = nullptr) const {
  const DenseCompressCfg& cfg = dense_cfg();
  if (!cfg.enabled) return orig_type;
  const char* role = dense_role_of(name);
  if (out_role) *out_role = role;
  if (!role) return orig_type;
  uint32_t want = 0;
  if (strcmp(role, "qkvz") == 0) want = cfg.qkvz;
  else if (strcmp(role, "ssm") == 0) want = cfg.ssm;
  else if (strcmp(role, "sh") == 0) want = cfg.sh;
  else if (strcmp(role, "hc") == 0) want = cfg.hc;
  else if (strcmp(role, "head") == 0) want = cfg.head;
  return dense_should_convert(orig_type, want) ? want : orig_type;
}

static size_t dense_gguf_bytes(uint32_t type, int N, int K) {
  return (size_t)N * (size_t)(K / 256) * (size_t)gguf_sb_bytes(type);
}

static void dense_quant_chunk(const float* src, int rows, int K, uint32_t dst_type, uint8_t* dst) {
  std::vector<uint8_t> q;
  if (dst_type == GGML_Q6_0) q = quantize_rows_q6_0(src, rows, K);
  else if (dst_type == GGML_Q5_0X) q = quantize_rows_q5_0x(src, rows, K);
  else if (dst_type == GGML_Q4_0) q = quantize_rows_q4_0(src, rows, K);
  else if (dst_type == GGML_Q8_0) q = quantize_rows_q8_0(src, rows, K);
  else throw std::runtime_error(std::string("dense_quant_chunk: unsupported target type ") + ggml_type_name(dst_type));
  memcpy(dst, q.data(), q.size());
}

static std::vector<uint8_t> dense_quant_f32_rows(const float* src, int N, int K, uint32_t dst_type) {
  if (K % 256) throw std::runtime_error("dense compression requires K % 256 == 0");
  const size_t rb = (size_t)(K / 256) * gguf_sb_bytes(dst_type);
  std::vector<uint8_t> out((size_t)N * rb);
  const int chunk = 64, nch = (N + chunk - 1) / chunk;
#pragma omp parallel for schedule(dynamic, 1)
  for (int c = 0; c < nch; ++c) {
    const int r0 = c * chunk, nr = std::min(chunk, N - r0);
    dense_quant_chunk(src + (size_t)r0 * K, nr, K, dst_type, out.data() + (size_t)r0 * rb);
  }
  return out;
}

static std::vector<uint8_t> dense_requant_rows(uint32_t src_type, const uint8_t* src_data, size_t src_rb, int N, int K,
                                               uint32_t dst_type) {
  if (K % 256) throw std::runtime_error("dense compression requires K % 256 == 0");
  const size_t dst_rb = (size_t)(K / 256) * gguf_sb_bytes(dst_type);
  std::vector<uint8_t> out((size_t)N * dst_rb);
  const int chunk = 64, nch = (N + chunk - 1) / chunk;
#pragma omp parallel for schedule(dynamic, 1)
  for (int c = 0; c < nch; ++c) {
    const int r0 = c * chunk, nr = std::min(chunk, N - r0);
    std::vector<float> tmp((size_t)nr * K);
    for (int r = 0; r < nr; ++r) dequant_row(src_type, src_data + (size_t)(r0 + r) * src_rb, K, tmp.data() + (size_t)r * K);
    dense_quant_chunk(tmp.data(), nr, K, dst_type, out.data() + (size_t)r0 * dst_rb);
  }
  return out;
}

void dense_begin_load() {
  dense_hit_map_.clear();
  dense_write_entries_.clear();
  dense_write_err_ = false;
  dense_stat_tensors_ = 0;
  dense_stat_orig_b_ = 0;
  dense_stat_cmp_b_ = 0;
  if (dense_read_fp_) { fclose(dense_read_fp_); dense_read_fp_ = nullptr; }
  if (dense_write_fp_) { fclose(dense_write_fp_); dense_write_fp_ = nullptr; }
  dense_cache_status_ = "off";
  if (opt.dry || !dense_cfg().enabled) return;

  const DenseCompressCfg& cfg = dense_cfg();
  const bool cache_on = !getenv("ARC_DENSE_CACHE") || atoi(getenv("ARC_DENSE_CACHE")) != 0;
  if (!cache_on) {
    dense_cache_status_ = "no-cache (ARC_DENSE_CACHE=0)";
    return;
  }

  namespace fs = std::filesystem;
  std::error_code ec;
  const uint64_t gsize = fs::file_size(path_, ec);
  const int64_t gtime = (int64_t)fs::last_write_time(path_, ec).time_since_epoch().count();
  const std::string stem = fs::path(path_).stem().string();
  uint64_t fp = 14695981039346656037ull;
  auto mix = [&](const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { fp ^= b[i]; fp *= 1099511628211ull; }
  };
  const char tag[8] = {'D', 'Z', 'W', 'C', '0', '0', '0', '1'};
  mix(tag, 8);
  mix(&gsize, 8);
  mix(&gtime, 8);
  mix(&opt.tp_rank, sizeof(opt.tp_rank));
  mix(&opt.tp_size, sizeof(opt.tp_size));
  const char* tpw = getenv("ARC_TP_WEIGHTS");
  if (tpw) mix(tpw, strlen(tpw));
  mix(cfg.accuracy.data(), cfg.accuracy.size());
  mix(&cfg.qkvz, 4);
  mix(&cfg.ssm, 4);
  mix(&cfg.sh, 4);
  mix(&cfg.hc, 4);
  mix(&cfg.head, 4);

  char fname[128];
  snprintf(fname, sizeof fname, "dense_%016llx_r%dw%d.bin", (unsigned long long)fp, opt.tp_rank, opt.tp_size);
  dense_cache_path_ = ExpertStore::place(path_, stem, fname, false);
  dense_tmp_path_ = dense_cache_path_ + ".tmp";

  // Check for valid cache hit first.
  if (fs::exists(dense_cache_path_, ec)) {
    FILE* f = fopen(dense_cache_path_.c_str(), "rb");
    DenseCacheHdr h{};
    if (f && fread(&h, sizeof h, 1, f) == 1 && memcmp(h.magic, "DZWC0001", 8) == 0 && h.version == 1 &&
        h.complete == 1 && h.fingerprint == fp && fseeko(f, (off_t)h.table_off, SEEK_SET) == 0) {
      bool ok = true;
      for (uint32_t i = 0; i < h.n_entries && ok; ++i) {
        uint32_t nlen = 0, ty = 0;
        int32_t N = 0, K = 0;
        uint64_t off = 0, nb = 0;
        if (fread(&nlen, 4, 1, f) != 1 || nlen == 0 || nlen > 512 || fread(&ty, 4, 1, f) != 1 ||
            fread(&N, 4, 1, f) != 1 || fread(&K, 4, 1, f) != 1 || fread(&off, 8, 1, f) != 1 ||
            fread(&nb, 8, 1, f) != 1) {
          ok = false;
          break;
        }
        std::string ename(nlen, '\0');
        if (fread(ename.data(), 1, nlen, f) != nlen) { ok = false; break; }
        dense_hit_map_[ename] = DenseCacheEntry{ename, ty, N, K, off, nb};
      }
      if (ok && dense_hit_map_.size() == h.n_entries) {
        dense_read_fp_ = f;
        dense_cache_status_ = "cache hit";
        return;
      }
      dense_hit_map_.clear();
    }
    if (f) fclose(f);
  }

  // Cache miss: estimate compressed sidecar size and require >= need + 5 GiB headroom before creating .tmp.
  uint64_t est_need = 64ull << 20;
  for (const auto& t : f_.tensors) {
    const uint32_t target = dense_target_type(t.name, t.type);
    if (target == t.type || t.dims.size() < 2) continue;
    const uint64_t kp = (uint64_t)padded_k((int)t.dims[0]);
    const uint64_t nb = t.dims[1] * (kp / 256) * (uint64_t)gguf_sb_bytes(target);
    const bool replicated = (t.name.find("hc_") != std::string::npos || t.name.find("_inject.") != std::string::npos);
    est_need += replicated || opt.tp_size <= 1 ? nb : (nb + opt.tp_size - 1) / (uint64_t)opt.tp_size;
  }
  constexpr uint64_t kHeadroom = 5ull << 30;
  const fs::path cdir = fs::path(dense_cache_path_).parent_path();
  const auto sp = fs::space(cdir.empty() ? fs::path(".") : cdir, ec);
  if (!ec && (uint64_t)sp.available < est_need + kHeadroom) {
    dense_cache_status_ = "on-the-fly (low disk)";
    if (!tp_on() || opt.tp_rank == 0)
      zlog::eprintf("inferzero: ARC_DENSE_CACHE auto-fallback to 0: %s needs %.2f GiB + 5.0 GiB headroom, only %.1f GiB free\n",
                    dense_cache_path_.c_str(), est_need / 1073741824.0, sp.available / 1073741824.0);
    return;
  }

  dense_write_fp_ = fopen(dense_tmp_path_.c_str(), "wb");
  if (!dense_write_fp_) {
    dense_cache_status_ = "on-the-fly (open failed)";
    return;
  }
  DenseCacheHdr zero_hdr{};
  memcpy(zero_hdr.magic, "DZWC0001", 8);
  zero_hdr.version = 1;
  zero_hdr.fingerprint = fp;
  if (fwrite(&zero_hdr, sizeof zero_hdr, 1, dense_write_fp_) != 1) {
    fclose(dense_write_fp_);
    dense_write_fp_ = nullptr;
    fs::remove(dense_tmp_path_, ec);
    dense_cache_status_ = "on-the-fly (write failed)";
    return;
  }
  dense_write_off_ = sizeof(DenseCacheHdr);
  dense_write_fp_hash_ = fp;
  dense_cache_status_ = "cache miss (saved)";
}

std::vector<uint8_t> dense_fetch_or_requant(const std::string& key, uint32_t src_type, const uint8_t* src_data,
                                            size_t src_rb, int N, int K, uint32_t dst_type, uint64_t orig_bytes) {
  std::vector<uint8_t> out;
  bool from_cache = false;
  if (dense_read_fp_) {
    auto it = dense_hit_map_.find(key);
    if (it != dense_hit_map_.end() && it->second.type == dst_type && it->second.N == N && it->second.K == K) {
      out.resize(it->second.nbytes);
      if (fseeko(dense_read_fp_, (off_t)it->second.off, SEEK_SET) == 0 &&
          fread(out.data(), 1, out.size(), dense_read_fp_) == out.size()) {
        from_cache = true;
      } else {
        out.clear();
      }
    }
  }
  if (!from_cache) {
    out = dense_requant_rows(src_type, src_data, src_rb, N, K, dst_type);
    if (dense_write_fp_ && !dense_write_err_) {
      if (fwrite(out.data(), 1, out.size(), dense_write_fp_) != out.size()) {
        dense_write_err_ = true;
      } else {
        dense_write_entries_.push_back(DenseCacheEntry{key, dst_type, N, K, dense_write_off_, out.size()});
        dense_write_off_ += out.size();
      }
    }
  }
  ++dense_stat_tensors_;
  dense_stat_orig_b_ += orig_bytes;
  dense_stat_cmp_b_ += out.size();
  return out;
}

std::vector<uint8_t> dense_fetch_or_quant_f32(const std::string& key, const float* src_f32, int N, int K,
                                              uint32_t dst_type, uint64_t orig_bytes) {
  std::vector<uint8_t> out;
  bool from_cache = false;
  if (dense_read_fp_) {
    auto it = dense_hit_map_.find(key);
    if (it != dense_hit_map_.end() && it->second.type == dst_type && it->second.N == N && it->second.K == K) {
      out.resize(it->second.nbytes);
      if (fseeko(dense_read_fp_, (off_t)it->second.off, SEEK_SET) == 0 &&
          fread(out.data(), 1, out.size(), dense_read_fp_) == out.size()) {
        from_cache = true;
      } else {
        out.clear();
      }
    }
  }
  if (!from_cache) {
    out = dense_quant_f32_rows(src_f32, N, K, dst_type);
    if (dense_write_fp_ && !dense_write_err_) {
      if (fwrite(out.data(), 1, out.size(), dense_write_fp_) != out.size()) {
        dense_write_err_ = true;
      } else {
        dense_write_entries_.push_back(DenseCacheEntry{key, dst_type, N, K, dense_write_off_, out.size()});
        dense_write_off_ += out.size();
      }
    }
  }
  ++dense_stat_tensors_;
  dense_stat_orig_b_ += orig_bytes;
  dense_stat_cmp_b_ += out.size();
  return out;
}

void dense_end_load(bool ok) {
  if (dense_read_fp_) { fclose(dense_read_fp_); dense_read_fp_ = nullptr; }
  namespace fs = std::filesystem;
  std::error_code ec;
  if (dense_write_fp_) {
    DenseCacheHdr hdr{};
    memcpy(hdr.magic, "DZWC0001", 8);
    hdr.version = 1;
    hdr.fingerprint = dense_write_fp_hash_;
    fseeko(dense_write_fp_, (off_t)dense_write_off_, SEEK_SET);
    const uint64_t table_off = dense_write_off_;
    if (ok && !dense_write_err_) {
      for (const DenseCacheEntry& e : dense_write_entries_) {
        const uint32_t nlen = (uint32_t)e.name.size();
        if (fwrite(&nlen, 4, 1, dense_write_fp_) != 1 || fwrite(&e.type, 4, 1, dense_write_fp_) != 1 ||
            fwrite(&e.N, 4, 1, dense_write_fp_) != 1 || fwrite(&e.K, 4, 1, dense_write_fp_) != 1 ||
            fwrite(&e.off, 8, 1, dense_write_fp_) != 1 || fwrite(&e.nbytes, 8, 1, dense_write_fp_) != 1 ||
            fwrite(e.name.data(), 1, nlen, dense_write_fp_) != nlen) {
          dense_write_err_ = true;
          break;
        }
      }
      if (!dense_write_err_) {
        hdr.complete = 1;
        hdr.table_off = table_off;
        hdr.n_entries = (uint32_t)dense_write_entries_.size();
        fseeko(dense_write_fp_, 0, SEEK_SET);
        if (fwrite(&hdr, sizeof hdr, 1, dense_write_fp_) != 1 || fflush(dense_write_fp_) != 0)
          dense_write_err_ = true;
      }
    }
    fclose(dense_write_fp_);
    dense_write_fp_ = nullptr;
    if (ok && !dense_write_err_) {
      fs::rename(dense_tmp_path_, dense_cache_path_, ec);
      if (ec) dense_cache_status_ = "on-the-fly (rename failed)";
    } else {
      fs::remove(dense_tmp_path_, ec);
      dense_cache_status_ = "on-the-fly (write error)";
    }
  }
  if (!opt.dry && dense_stat_tensors_ > 0) {
    const DenseCompressCfg& cfg = dense_cfg();
    const double ob = dense_stat_orig_b_ / 1073741824.0, cb = dense_stat_cmp_b_ / 1073741824.0;
    auto tn = [](uint32_t t) -> const char* { return t ? ggml_type_name(t) : "orig"; };
    LOG_INF("dense compress%s: accuracy=%s [qkvz=%s ssm=%s sh=%s hc=%s head=%s], %s, %d tensors: %.2f -> %.2f GiB (saved %.2f GiB)\n",
            tp_on() ? (" [r" + std::to_string(opt.tp_rank) + "]").c_str() : "",
            cfg.accuracy.c_str(), tn(cfg.qkvz), tn(cfg.ssm), tn(cfg.sh), tn(cfg.hc), tn(cfg.head),
            dense_cache_status_.c_str(), dense_stat_tensors_, ob, cb, ob - cb);
  }
}

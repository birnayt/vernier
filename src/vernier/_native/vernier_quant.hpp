#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
#include <chrono>
#ifndef VERNIER_OMP_SHIM_DEFINED
#define VERNIER_OMP_SHIM_DEFINED
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_thread_num() { return 0; }
static inline double omp_get_wtime() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#endif
#endif

namespace vernier {

static inline uint64_t q_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t q_fnv1a(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : s) { h ^= c; h *= 0x100000001b3ULL; }
    return h;
}

// Pack ACGT strings up to 28 bp into a single uint64_t:
//   bit 63 == 0 -> inline 2-bit packed: bits [58..62] = length (0..28), bits [0..2L-1] = 2-bit bases
//   bit 63 == 1 -> fallback string-pool index in bits [0..62] (for >28 bp or strings containing 'N'/non-ACGT)
static inline bool pack_dna_inline_ptr(const char* s, size_t n, uint64_t& out) {
    if (n > 28) return false;
    static constexpr uint8_t LUT[256] = {
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,0,4,1,4,4,4,2,4,4,4,4,4,4,4,4, 4,4,4,4,3,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
        4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    };
    uint64_t v = uint64_t(n) << 58;
    for (size_t i = 0; i < n; ++i) {
        uint8_t b = LUT[static_cast<unsigned char>(s[i])];
        if (b >= 4) return false;
        v |= (uint64_t(b) << (2 * i));
    }
    out = v;
    return true;
}

static inline bool pack_dna_inline(const std::string& s, uint64_t& out) {
    if (s.size() > 28) return false;
    uint64_t v = uint64_t(s.size()) << 58;
    for (size_t i = 0; i < s.size(); ++i) {
        uint64_t b = 4;
        switch (s[i]) {
            case 'A': case 'a': b = 0; break;
            case 'C': case 'c': b = 1; break;
            case 'G': case 'g': b = 2; break;
            case 'T': case 't': b = 3; break;
            default: return false;
        }
        v |= (b << (2 * i));
    }
    out = v;
    return true;
}

static inline std::string unpack_dna_inline(uint64_t pk) {
    static constexpr char T[4] = {'A', 'C', 'G', 'T'};
    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
    std::string out(L, 'A');
    for (size_t i = 0; i < L; ++i) out[i] = T[(pk >> (2 * i)) & 3ULL];
    return out;
}

static inline size_t packed_dna_len(uint64_t pk, const std::vector<std::string>& fallback_pool) {
    if ((pk >> 63) == 0) return static_cast<size_t>((pk >> 58) & 31ULL);
    return fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)].size();
}

static inline std::string packed_dna_str(uint64_t pk, const std::vector<std::string>& fallback_pool) {
    if ((pk >> 63) == 0) return unpack_dna_inline(pk);
    return fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
}

// Fixed-size 32-byte disk-spillable molecule record (zero heap allocations per read!)
struct PackedRec {
    uint64_t cb_pk;   // inline 2-bit DNA or fallback pool key (bit 63 == 1)
    uint64_t umi_pk;  // inline 2-bit DNA or fallback pool key (bit 63 == 1)
    uint32_t g_eq_id;
    uint32_t t_eq_id; // UINT32_MAX if none
    uint32_t status;  // 0=spliced, 1=unspliced, 2=ambiguous
    float pep;
};
static_assert(sizeof(PackedRec) == 32, "PackedRec must be exactly 32 bytes");

struct VecU32Hash {
    size_t operator()(const std::vector<uint32_t>& v) const noexcept {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (uint32_t x : v) { h ^= x; h *= 0x100000001b3ULL; }
        return static_cast<size_t>(h);
    }
};

// Bounded-RAM Barcode-Hash Sharded Accumulator:
//   - Keeps records in RAM for small runs (<= spill_threshold, default 4M mapped reads = 128 MB -> zero disk overhead!)
//   - Automatically spills to 32 RAII barcode-hash binary shard files in $TMPDIR for 50M-2B read datasets (bounded spill memory)
struct MolAccumulator {
    static constexpr uint32_t N_SHARDS = 32;

    std::vector<std::string> cb_fallback_pool;
    std::unordered_map<std::string, uint64_t> cb_fallback_map;
    std::vector<std::string> umi_fallback_pool;
    std::unordered_map<std::string, uint64_t> umi_fallback_map;

    // Compact global barcode counts (~24 B per distinct CB) + 64-byte exact UMI base composition for Rényi-2 M_eff
    std::unordered_map<uint64_t, uint64_t> cb_counts;
    std::unordered_map<uint64_t, uint64_t> cb_counts_sh[N_SHARDS];
    void merge_shard_cb_counts() {
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            if (cb_counts_sh[sh].empty()) continue;
            for (const auto& [pk, cnt] : cb_counts_sh[sh]) cb_counts[pk] += cnt;
            cb_counts_sh[sh].clear();
        }
    }
    uint64_t umi_base_cnt[4] = {0, 0, 0, 0};
    uint64_t umi_len_sum = 0;
    uint64_t umi_n_obs = 0;
    size_t min_umi_len = SIZE_MAX;
    size_t max_umi_len = 0;

    struct GeneEqKey {
        std::vector<uint32_t> genes;
        std::vector<uint8_t> masks;
        std::vector<uint8_t> weights;
        bool operator==(const GeneEqKey& o) const {
            return genes == o.genes && masks == o.masks && weights == o.weights;
        }
    };
    struct GeneEqKeyHash {
        size_t operator()(const GeneEqKey& k) const noexcept {
            uint64_t h = 0xcbf29ce484222325ULL;
            for (uint32_t x : k.genes) { h ^= x; h *= 0x100000001b3ULL; }
            h ^= 0x9e3779b97f4a7c15ULL;
            for (uint8_t x : k.masks) { h ^= x; h *= 0x100000001b3ULL; }
            for (uint8_t x : k.weights) { h ^= x; h *= 0x100000001b3ULL; }
            return static_cast<size_t>(h);
        }
    };
    struct GeneEqMeta {
        std::vector<uint8_t> masks;   // empty when single-gene (use rec.status)
        std::vector<uint8_t> weights; // empty when single-gene or all-255
    };
    std::vector<std::vector<uint32_t>> gene_eq_pool;
    std::vector<GeneEqMeta> gene_eq_meta;
    // gene_eq_meta stores per-gene splice masks & alignment likelihood weights (parallel to gene_eq_pool)
    std::unordered_map<GeneEqKey, uint32_t, GeneEqKeyHash> gene_eq_map;
    std::vector<uint32_t> single_gene_eq_id;

    std::vector<std::vector<uint32_t>> tx_eq_pool;
    std::unordered_map<std::vector<uint32_t>, uint32_t, VecU32Hash> tx_eq_map;
    std::vector<uint32_t> single_tx_eq_id;

    std::vector<PackedRec> shard_bufs[N_SHARDS];
    std::string shard_paths[N_SHARDS];
    FILE* shard_fps[N_SHARDS] = {nullptr};
    uint64_t shard_disk_recs[N_SHARDS] = {0};
    bool spilled = false;
    uint64_t total_recs = 0;
    uint64_t spill_threshold = 4000000ULL; // 4M records (~128 MB); overridable via VERNIER_SPILL_RECORDS
    std::string spill_prefix;

    MolAccumulator() {
        if (const char* env = std::getenv("VERNIER_SPILL_RECORDS")) {
            long long v = std::atoll(env);
            if (v > 0) spill_threshold = static_cast<uint64_t>(v);
        }
        const char* tmpd = std::getenv("VERNIER_TMPDIR");
        if (!tmpd || !tmpd[0]) tmpd = std::getenv("TMPDIR");
        if (!tmpd || !tmpd[0]) tmpd = "/tmp";
        spill_prefix = std::string(tmpd) + "/vernier_qspill_" + std::to_string(getpid()) + "_" +
                       std::to_string(reinterpret_cast<uintptr_t>(this));
    }

    ~MolAccumulator() { cleanup_spill(); }
    MolAccumulator(const MolAccumulator&) = delete;
    MolAccumulator& operator=(const MolAccumulator&) = delete;

    void cleanup_spill() {
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            if (shard_fps[sh]) { std::fclose(shard_fps[sh]); shard_fps[sh] = nullptr; }
            if (!shard_paths[sh].empty()) { std::remove(shard_paths[sh].c_str()); shard_paths[sh].clear(); }
        }
    }

    uint64_t encode_cb(const std::string& s) {
        uint64_t pk = 0;
        if (pack_dna_inline(s, pk)) return pk;
        auto [it, ins] = cb_fallback_map.emplace(s, (1ULL << 63) | static_cast<uint64_t>(cb_fallback_pool.size()));
        if (ins) cb_fallback_pool.push_back(s);
        return it->second;
    }

    uint64_t encode_umi(const std::string& s) {
        uint64_t pk = 0;
        if (pack_dna_inline(s, pk)) return pk;
        auto [it, ins] = umi_fallback_map.emplace(s, (1ULL << 63) | static_cast<uint64_t>(umi_fallback_pool.size()));
        if (ins) umi_fallback_pool.push_back(s);
        return it->second;
    }

    uint32_t intern_gene_eq_raw(
        const uint32_t* g_ptr, uint32_t g_len, uint8_t status,
        const uint8_t* gm_ptr, const uint8_t* gw_ptr
    ) {
        if (__builtin_expect(g_len == 1, 1)) {
            uint32_t g = g_ptr[0];
            if (__builtin_expect(g >= single_gene_eq_id.size(), 0)) single_gene_eq_id.resize(g + 1024, UINT32_MAX);
            uint32_t& id = single_gene_eq_id[g];
            if (__builtin_expect(id == UINT32_MAX, 0)) {
                id = static_cast<uint32_t>(gene_eq_pool.size());
                gene_eq_pool.push_back({g});
                gene_eq_meta.push_back({});
            }
            return id;
        }
        GeneEqKey key;
        key.genes.assign(g_ptr, g_ptr + g_len);
        if (gm_ptr) key.masks.assign(gm_ptr, gm_ptr + g_len);
        else key.masks.assign(g_len, static_cast<uint8_t>(1u << std::min<uint8_t>(2, status)));
        bool all_255 = true;
        if (gw_ptr) {
            for (uint32_t i = 0; i < g_len; ++i) if (gw_ptr[i] != 255) { all_255 = false; break; }
            if (!all_255) key.weights.assign(gw_ptr, gw_ptr + g_len);
        }
        auto [it, ins] = gene_eq_map.emplace(std::move(key), static_cast<uint32_t>(gene_eq_pool.size()));
        if (ins) {
            gene_eq_pool.push_back(it->first.genes);
            gene_eq_meta.push_back({it->first.masks, it->first.weights});
        }
        return it->second;
    }

    uint32_t intern_tx_eq_raw(const uint32_t* t_ptr, uint32_t t_len) {
        if (t_len == 0) return UINT32_MAX;
        if (t_len == 1) {
            uint32_t t = t_ptr[0];
            if (t >= single_tx_eq_id.size()) single_tx_eq_id.resize(t + 4096, UINT32_MAX);
            uint32_t& id = single_tx_eq_id[t];
            if (id == UINT32_MAX) { id = static_cast<uint32_t>(tx_eq_pool.size()); tx_eq_pool.push_back({t}); }
            return id;
        }
        std::vector<uint32_t> tv(t_ptr, t_ptr + t_len);
        auto [it, ins] = tx_eq_map.emplace(std::move(tv), static_cast<uint32_t>(tx_eq_pool.size()));
        if (ins) tx_eq_pool.push_back(it->first);
        return it->second;
    }

    uint32_t intern_gene_eq(
        const std::vector<uint32_t>& v,
        uint8_t status,
        const std::vector<uint8_t>* masks = nullptr,
        const std::vector<uint8_t>* weights = nullptr
    ) {
        if (v.size() == 1) {
            uint32_t g = v[0];
            if (g >= single_gene_eq_id.size()) single_gene_eq_id.resize(g + 1024, UINT32_MAX);
            uint32_t& id = single_gene_eq_id[g];
            if (id == UINT32_MAX) {
                id = static_cast<uint32_t>(gene_eq_pool.size());
                gene_eq_pool.push_back(v);
                gene_eq_meta.push_back({});
            }
            return id;
        }
        GeneEqKey key;
        key.genes = v;
        if (masks && masks->size() == v.size()) key.masks = *masks;
        else key.masks.assign(v.size(), static_cast<uint8_t>(1u << std::min<uint8_t>(2, status)));
        bool all_255 = true;
        if (weights && weights->size() == v.size()) {
            for (uint8_t w : *weights) if (w != 255) { all_255 = false; break; }
            if (!all_255) key.weights = *weights;
        }
        auto [it, ins] = gene_eq_map.emplace(std::move(key), static_cast<uint32_t>(gene_eq_pool.size()));
        if (ins) {
            gene_eq_pool.push_back(it->first.genes);
            gene_eq_meta.push_back({it->first.masks, it->first.weights});
        }
        return it->second;
    }

    uint32_t intern_tx_eq(const std::vector<uint32_t>& v) {
        if (v.empty()) return UINT32_MAX;
        if (v.size() == 1) {
            uint32_t t = v[0];
            if (t >= single_tx_eq_id.size()) single_tx_eq_id.resize(t + 4096, UINT32_MAX);
            uint32_t& id = single_tx_eq_id[t];
            if (id == UINT32_MAX) { id = static_cast<uint32_t>(tx_eq_pool.size()); tx_eq_pool.push_back(v); }
            return id;
        }
        auto [it, ins] = tx_eq_map.emplace(v, static_cast<uint32_t>(tx_eq_pool.size()));
        if (ins) tx_eq_pool.push_back(v);
        return it->second;
    }

    inline uint32_t shard_for(uint64_t cb_pk) const {
        uint64_t h = ((cb_pk >> 63) == 0) ? q_mix64(cb_pk) : q_fnv1a(cb_fallback_pool[static_cast<size_t>(cb_pk & 0x7FFFFFFFFFFFFFFFULL)]);
        return static_cast<uint32_t>(h) & (N_SHARDS - 1);
    }

    void flush_shard_to_disk(uint32_t sh) {
        if (!shard_fps[sh]) {
            shard_paths[sh] = spill_prefix + "_s" + std::to_string(sh) + ".bin";
            shard_fps[sh] = std::fopen(shard_paths[sh].c_str(), "wb");
            if (!shard_fps[sh]) throw std::runtime_error("Cannot open quantification spill shard: " + shard_paths[sh]);
        }
        if (!shard_bufs[sh].empty()) {
            size_t n = shard_bufs[sh].size();
            if (std::fwrite(shard_bufs[sh].data(), sizeof(PackedRec), n, shard_fps[sh]) != n)
                throw std::runtime_error("Disk write error on quantification spill shard (check TMPDIR space)");
            shard_disk_recs[sh] += n;
            shard_bufs[sh].clear();
        }
    }

    void trigger_spill() {
        if (spilled) return;
        spilled = true;
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            flush_shard_to_disk(sh);
            shard_bufs[sh].shrink_to_fit();
            shard_bufs[sh].reserve(4096);
        }
    }

    void finalize_writes() {
        if (!spilled) return;
        for (uint32_t sh = 0; sh < N_SHARDS; ++sh) {
            flush_shard_to_disk(sh);
            if (shard_fps[sh]) {
                if (std::fclose(shard_fps[sh]) != 0) throw std::runtime_error("Failed closing quantification spill shard");
                shard_fps[sh] = nullptr;
            }
            shard_bufs[sh].clear();
            shard_bufs[sh].shrink_to_fit();
        }
    }

    void add(const std::string& cb, const std::string& umi,
             const std::vector<uint32_t>& genes, const std::vector<uint32_t>& txs,
             uint8_t status, float pep,
             const std::vector<uint8_t>* gene_masks = nullptr,
             const std::vector<uint8_t>* gene_weights = nullptr) {
        if (genes.empty()) return;
        uint64_t cb_pk = encode_cb(cb);
        uint64_t umi_pk = encode_umi(umi);
        uint32_t gid = intern_gene_eq(genes, status, gene_masks, gene_weights);
        uint32_t tid = intern_tx_eq(txs);
        cb_counts[cb_pk]++;
        if (!umi.empty()) {
            umi_n_obs++;
            umi_len_sum += umi.size();
            if (umi.size() < min_umi_len) min_umi_len = umi.size();
            if (umi.size() > max_umi_len) max_umi_len = umi.size();
            for (char c : umi) {
                switch (c) {
                    case 'A': case 'a': umi_base_cnt[0]++; break;
                    case 'C': case 'c': umi_base_cnt[1]++; break;
                    case 'G': case 'g': umi_base_cnt[2]++; break;
                    case 'T': case 't': umi_base_cnt[3]++; break;
                    default: break;
                }
            }
        }
        uint32_t sh = shard_for(cb_pk);
        shard_bufs[sh].push_back({cb_pk, umi_pk, gid, tid, uint32_t(status), pep});
        total_recs++;
        if (!spilled && total_recs >= spill_threshold) trigger_spill();
        else if (spilled && shard_bufs[sh].size() >= 8192) flush_shard_to_disk(sh);
    }

    // Load all records of raw shard `sh` into `out` (zero-copy move if in-memory, fread if spilled)
    void read_raw_shard(uint32_t sh, std::vector<PackedRec>& out) const {
        if (!spilled) {
            out = shard_bufs[sh];
            return;
        }
        out.clear();
        if (shard_paths[sh].empty()) return;
        if (shard_disk_recs[sh] == 0) return;
        FILE* f = std::fopen(shard_paths[sh].c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open VERNIER raw spill shard for read: " + shard_paths[sh]);
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        size_t n = (sz > 0) ? (static_cast<size_t>(sz) / sizeof(PackedRec)) : 0;
        out.resize(n);
        if (n && std::fread(out.data(), sizeof(PackedRec), n, f) != n) {
            std::fclose(f);
            throw std::runtime_error("Truncated quantification spill shard read");
        }
        std::fclose(f);
    }
};

struct CSRMatrix {
    uint32_t n_rows = 0;
    uint32_t n_cols = 0;
    std::vector<int64_t> indptr;
    std::vector<int32_t> indices;
    std::vector<float> data;
    void clear_and_free() {
        std::vector<int64_t>().swap(indptr);
        std::vector<int32_t>().swap(indices);
        std::vector<float>().swap(data);
        n_rows = n_cols = 0;
    }
};

struct QuantResult {
    std::vector<std::string> obs_names;
    std::vector<int64_t> obs_reads;
    std::vector<float> obs_umis;
    std::vector<int64_t> obs_genes;
    std::vector<float> obs_pep;
    std::vector<float> obs_p_cell;
    std::vector<uint8_t> obs_is_cell;

    CSRMatrix X_tot, X_spl, X_uns, X_amb, X_iso, X_internal;
    double quant_sec = 0.0;
    double umi_m_eff = 0.0;
    int64_t n_cells_called = 0;
    int64_t n_bc_merged = 0;
    int64_t n_oversaturated_entries = 0;
    bool used_disk_spill = false;
};

struct EqItem {
    std::vector<uint32_t> genes;
    double count;
    std::vector<float> weights; // optional per-gene likelihood weights (empty => all 1.0)
};

// Monotone SQUAREM Pure Per-Cell EM Solver with optional alignment likelihood weights
static inline void solve_cell_em_squarem(
    const std::vector<EqItem>& items_in,
    std::vector<std::pair<uint32_t, double>>& out_counts,
    std::unordered_map<uint32_t, double>& out_theta,
    double tol = 1e-3,
    int max_iter = 200
) {
    out_counts.clear();
    out_theta.clear();
    if (items_in.empty()) return;

    bool all_unique = true;
    for (const auto& it : items_in) {
        if (it.genes.size() > 1) { all_unique = false; break; }
    }
    if (all_unique) {
        double tot = 0.0;
        for (const auto& it : items_in) tot += it.count;
        out_counts.reserve(items_in.size());
        for (const auto& it : items_in) {
            out_counts.push_back({it.genes[0], it.count});
            out_theta[it.genes[0]] = (tot > 0.0) ? (it.count / tot) : 0.0;
        }
        return;
    }

    std::vector<uint32_t> genes_set;
    genes_set.reserve(items_in.size() * 2);
    for (const auto& it : items_in) for (uint32_t g : it.genes) genes_set.push_back(g);
    std::sort(genes_set.begin(), genes_set.end());
    genes_set.erase(std::unique(genes_set.begin(), genes_set.end()), genes_set.end());
    const size_t G = genes_set.size();
    std::unordered_map<uint32_t, uint32_t> g2i;
    g2i.reserve(G * 2);
    for (size_t i = 0; i < G; ++i) g2i[genes_set[i]] = static_cast<uint32_t>(i);

    struct LocalEq { std::vector<uint32_t> idxs; std::vector<double> w; double c; };
    std::vector<LocalEq> items;
    items.reserve(items_in.size());
    double tot = 0.0;
    for (const auto& it : items_in) {
        std::vector<uint32_t> idxs; idxs.reserve(it.genes.size());
        for (uint32_t g : it.genes) idxs.push_back(g2i[g]);
        std::vector<double> wv;
        if (!it.weights.empty() && it.weights.size() == it.genes.size()) {
            wv.resize(it.weights.size());
            for (size_t j = 0; j < it.weights.size(); ++j) wv[j] = double(it.weights[j]);
        }
        items.push_back({std::move(idxs), std::move(wv), it.count});
        tot += it.count;
    }
    if (tot <= 0.0) return;

    std::vector<double> theta(G, 1.0 / double(G));
    const double inv_denom = 1.0 / tot;

    auto loglik = [&](const std::vector<double>& th) -> double {
        double ll = 0.0;
        for (const auto& [idxs, wv, c] : items) {
            double s = 0.0;
            if (wv.empty()) { for (uint32_t k : idxs) s += th[k]; }
            else { for (size_t j = 0; j < idxs.size(); ++j) s += wv[j] * th[idxs[j]]; }
            ll += c * std::log(std::max(1e-300, s));
        }
        return ll;
    };

    auto em_step = [&](const std::vector<double>& th, std::vector<double>& dst) {
        dst.assign(G, 0.0);
        for (const auto& [idxs, wv, c] : items) {
            if (idxs.size() == 1) { dst[idxs[0]] += c; continue; }
            double s = 0.0;
            if (wv.empty()) {
                for (uint32_t k : idxs) s += th[k];
                if (s > 1e-300) {
                    double inv = c / s;
                    for (uint32_t k : idxs) dst[k] += th[k] * inv;
                } else {
                    double w = c / double(idxs.size());
                    for (uint32_t k : idxs) dst[k] += w;
                }
            } else {
                for (size_t j = 0; j < idxs.size(); ++j) s += wv[j] * th[idxs[j]];
                if (s > 1e-300) {
                    double inv = c / s;
                    for (size_t j = 0; j < idxs.size(); ++j) dst[idxs[j]] += (wv[j] * th[idxs[j]]) * inv;
                } else {
                    double ws = 0.0;
                    for (double x : wv) ws += x;
                    double inv = (ws > 1e-300) ? (c / ws) : (c / double(idxs.size()));
                    for (size_t j = 0; j < idxs.size(); ++j) dst[idxs[j]] += (ws > 1e-300 ? wv[j] : 1.0) * inv;
                }
            }
        }
        for (size_t i = 0; i < G; ++i) dst[i] *= inv_denom;
    };

    auto max_diff_mol = [&](const std::vector<double>& a, const std::vector<double>& b) -> double {
        double m = 0.0;
        for (size_t i = 0; i < G; ++i) m = std::max(m, std::abs(a[i] - b[i]) * tot);
        return m;
    };

    std::vector<double> t1(G), t2(G), tq(G), tq_em(G);
    for (int it = 0; it < max_iter; ++it) {
        em_step(theta, t1);
        if (max_diff_mol(t1, theta) < tol) { theta = t1; break; }
        em_step(t1, t2);
        if (max_diff_mol(t2, t1) < tol) { theta = t2; break; }
        double r2 = 0.0, v2 = 0.0;
        for (size_t i = 0; i < G; ++i) {
            double r = t1[i] - theta[i];
            double v = (t2[i] - t1[i]) - r;
            r2 += r * r; v2 += v * v;
        }
        const std::vector<double>* next_p = &t2;
        if (v2 > 1e-30) {
            double alpha = -std::sqrt(r2 / v2);
            if (alpha < -1.0) {
                alpha = std::max(alpha, -50.0);
                double sum_q = 0.0;
                for (size_t i = 0; i < G; ++i) {
                    double r = t1[i] - theta[i];
                    double v = (t2[i] - t1[i]) - r;
                    double q = std::max(0.0, theta[i] - 2.0 * alpha * r + alpha * alpha * v);
                    tq[i] = q; sum_q += q;
                }
                if (sum_q > 1e-12) {
                    double inv_q = 1.0 / sum_q;
                    for (size_t i = 0; i < G; ++i) tq[i] *= inv_q;
                    em_step(tq, tq_em);
                    if (loglik(tq_em) >= loglik(t2) - 1e-9) next_p = &tq_em;
                }
            }
        }
        if (max_diff_mol(*next_p, theta) < tol) { theta = *next_p; break; }
        theta = *next_p;
    }

    out_counts.reserve(G);
    out_theta.reserve(G * 2);
    for (size_t i = 0; i < G; ++i) {
        out_theta[genes_set[i]] = theta[i];
        double val = theta[i] * tot;
        if (val > 1e-9) out_counts.push_back({genes_set[i], val});
    }
}

// Helper: probe all 1-edit substitution neighbours of an inline 2-bit packed DNA key (3*L probes, ZERO heap alloc!)
template <typename Callback>
static inline void for_each_sub1_u64(uint64_t pk, Callback&& fn) {
    if ((pk >> 63) != 0) return;
    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
    for (size_t i = 0; i < L; ++i) {
        uint64_t sh = 2ULL * i;
        fn(pk ^ (1ULL << sh));
        fn(pk ^ (2ULL << sh));
        fn(pk ^ (3ULL << sh));
    }
}

// Helper: delete 1 base at position `pos` of an inline 2-bit packed DNA key (for variable-length long-read indel matching!)
static inline uint64_t del1_u64(uint64_t pk, size_t pos, size_t L) {
    uint64_t low_mask = (pos == 0) ? 0ULL : ((1ULL << (2ULL * pos)) - 1ULL);
    uint64_t low = pk & low_mask;
    uint64_t high = (pk & ((1ULL << 58) - 1ULL)) >> (2ULL * (pos + 1));
    return (uint64_t(L - 1) << 58) | low | (high << (2ULL * pos));
}

// Top-down acyclic cavity inversion for directional edit-1 star-collapse UMI saturation.
// Since r(c) = max(2, 2c - 1) > c strictly for all c >= 1, the survival dependency graph on the
// Hamming-1 graph is a strict DAG ordered by descending read count c:
//   s(c) = (1 - S_surv(max(2, 2c - 1)) * (k_nb / (3L)))^(3L),   S_surv(r) = sum_{k >= r} P_lam(k) * s(k)
// where P_lam is the compound-Poisson slot-count PMF computed via Panjer recursion from the empirical
// single-molecule PCR count PMF P_C, and k_nb = sum_j (1 - p_{2,j}) / p_{2,j} is the exact anisotropic
// Hamming-1 collision factor (equals 3L identically for uniform bases).
struct CavityInverter {
    bool valid = false;
    double u_peak = 0.0;
    double n_peak = 0.0;
    std::vector<double> u_tab;
    std::vector<double> n_tab;

    void fit(double m_eff, double L_umi, double k_nb, const uint64_t* pcr_hist, size_t max_c_in) {
        valid = false;
        u_tab.clear(); n_tab.clear();
        if (m_eff <= 100.0 || L_umi < 1.0) return;

        uint64_t tot_h = 0;
        size_t K_max = 0;
        for (size_t c = 1; c <= max_c_in; ++c) {
            tot_h += pcr_hist[c];
            if (pcr_hist[c] > 0) K_max = c;
        }
        if (tot_h < 20 || K_max == 0) return;

        std::vector<double> pc(K_max + 1, 0.0);
        double inv_th = 1.0 / double(tot_h);
        for (size_t c = 1; c <= K_max; ++c) pc[c] = double(pcr_hist[c]) * inv_th;

        const size_t C_max = std::min<size_t>(512, std::max<size_t>(64, K_max * 8));
        const double deg_geom = std::max(1.0, 3.0 * L_umi);
        const double aniso_scale = k_nb / deg_geom;
        std::vector<double> p_lam(C_max + 1, 0.0);
        std::vector<double> s_surv(C_max + 2, 0.0);

        auto eval_eu = [&](double lam) -> double {
            if (lam <= 0.0) return 0.0;
            // Panjer recursion for compound-Poisson PMF P_lam(c)
            p_lam[0] = std::exp(-std::min(lam, 100.0));
            double csum = p_lam[0];
            for (size_t c = 1; c <= C_max; ++c) {
                double acc = 0.0;
                size_t jlim = std::min(c, K_max);
                for (size_t j = 1; j <= jlim; ++j) {
                    if (pc[j] > 0.0) acc += double(j) * pc[j] * p_lam[c - j];
                }
                double v = (lam / double(c)) * acc;
                p_lam[c] = v;
                csum += v;
            }
            // Place truncated high-count tail above C_max (survives with probability ~1)
            s_surv[C_max + 1] = std::max(0.0, 1.0 - csum);
            for (size_t c = C_max; c >= 1; --c) {
                size_t r = std::max<size_t>(2, 2 * c - 1);
                double tail = (r <= C_max) ? s_surv[r] : s_surv[C_max + 1];
                double q_hit = std::clamp(tail * aniso_scale, 0.0, 1.0);
                double surv = std::pow(1.0 - q_hit, deg_geom);
                s_surv[c] = s_surv[c + 1] + p_lam[c] * surv;
            }
            return m_eff * s_surv[1];
        };

        // Golden-section search for the unimodal peak log(lam_peak) in [-10, 2.5]
        double lo = -10.0, hi = 2.5;
        constexpr double PHI = 0.6180339887498949;
        double x1 = hi - PHI * (hi - lo);
        double x2 = lo + PHI * (hi - lo);
        double f1 = eval_eu(std::exp(x1));
        double f2 = eval_eu(std::exp(x2));
        for (int it = 0; it < 40; ++it) {
            if (f1 < f2) {
                lo = x1; x1 = x2; f1 = f2;
                x2 = lo + PHI * (hi - lo);
                f2 = eval_eu(std::exp(x2));
            } else {
                hi = x2; x2 = x1; f2 = f1;
                x1 = hi - PHI * (hi - lo);
                f1 = eval_eu(std::exp(x1));
            }
        }
        double lam_peak = std::exp(0.5 * (lo + hi));
        u_peak = eval_eu(lam_peak);
        n_peak = lam_peak * m_eff;
        if (u_peak <= 0.0) return;

        constexpr size_t N_PTS = 256;
        u_tab.reserve(N_PTS + 1);
        n_tab.reserve(N_PTS + 1);
        u_tab.push_back(0.0);
        n_tab.push_back(0.0);
        // Geometric grid starting at <= 0.5 / m_eff (below u = 1) so the correction vanishes
        // smoothly as u -> 0 without linear-interpolation inflation on sparse 10–12 bp UMIs.
        const double lam_min = std::min(lam_peak * 0.5, 0.5 / m_eff);
        const double log_min = std::log(std::max(1e-18, lam_min));
        const double log_max = std::log(std::max(lam_min * 1.0001, lam_peak));
        for (size_t i = 0; i < N_PTS; ++i) {
            double frac = double(i) / double(N_PTS - 1);
            double lam = std::exp(log_min + frac * (log_max - log_min));
            double eu = eval_eu(lam);
            if (eu > u_tab.back()) {
                u_tab.push_back(eu);
                n_tab.push_back(lam * m_eff);
            }
        }
        if (u_tab.back() < u_peak) {
            u_tab.push_back(u_peak);
            n_tab.push_back(n_peak);
        }
        valid = (u_tab.size() >= 2);
    }

    inline double invert(double u, bool& oversat) const {
        oversat = false;
        if (!valid || u <= 0.0) return u;
        if (u >= u_tab.back()) { oversat = true; return n_tab.back(); }
        auto it = std::upper_bound(u_tab.begin(), u_tab.end(), u);
        size_t hi = static_cast<size_t>(it - u_tab.begin());
        if (hi == 0) return u;
        size_t lo = hi - 1;
        double du = u_tab[hi] - u_tab[lo];
        if (du <= 1e-18) return n_tab[lo];
        double alpha = (u - u_tab[lo]) / du;
        return n_tab[lo] + alpha * (n_tab[hi] - n_tab[lo]);
    }
};

// Full Native C++20/OpenMP Bounded-RAM Quantification Engine:
//   - Barcode-hash disk-sharded external spill for 500M-2B reads in bounded spill memory (bit-exact with in-memory!)
//   - 2-bit packed uint64_t neighbour probing (~24 B/item instead of 4.5 KB/CB & 3.3 KB/UMI!)
//   - Opt-in isoform CSR matrix (compute_isoforms) & incremental memory release
//   - 64-bit record indexing (zero uint32_t wrap above 4.29B reads!)

// Exact closed-form (zero-RNG) expected Bhattacharyya affinity E[sum_g sqrt(c_g * p_g)] under Mult(n, p),
// via Poissonization with exact 3rd-order series (lam < 0.05), exact Poisson sum (0.05..100),
// and exact O(1) asymptotic sqrt(lam * p) * (1 - 1/(8*lam)) for lam > 100.
static inline double exact_bhatt_mean(const std::vector<double>& p_nz, double n_val) {
    double mu_sum = 0.0;
    for (double pg : p_nz) {
        const double lam = n_val * pg;
        if (lam <= 0.0) continue;
        const double sp = std::sqrt(pg);
        if (lam < 0.05) {
            const double p1 = lam * std::exp(-lam);
            const double p2 = 0.5 * lam * p1;
            const double p3 = (1.0 / 3.0) * lam * p2;
            mu_sum += sp * (p1 + 1.4142135623730951 * p2 + 1.7320508075688772 * p3);
        } else if (lam > 100.0) {
            mu_sum += sp * std::sqrt(lam) * (1.0 - 1.0 / (8.0 * lam));
        } else {
            const double sq = std::sqrt(lam);
            const double log_lam = std::log(lam);
            const int c_lo = (lam > 25.0) ? std::max(1, static_cast<int>(std::floor(lam - 6.0 * sq))) : 1;
            const int c_hi = (lam > 25.0) ? static_cast<int>(std::ceil(lam + 6.0 * sq))
                                          : static_cast<int>(std::ceil(lam + 7.0 * sq + 5.0));
            double ef = 0.0;
            for (int c = c_lo; c <= c_hi; ++c) {
                const double cd = static_cast<double>(c);
                const double pmf = std::exp(cd * log_lam - lam - std::lgamma(cd + 1.0));
                ef += pmf * std::sqrt(cd) * sp;
            }
            mu_sum += ef;
        }
    }
    return mu_sum;
}

// Compute depth-invariant EM-unbiased excess Hellinger divergence h2_j = max(0, 1 - B_j / E[B | u_j, p_ref])
// for candidate droplets against reference profile p_ref (20-point log-UMI grid, OpenMP-parallel, zero RNG).
static inline std::vector<double> compute_depth_invariant_h2(
    const QuantResult& qr,
    const std::vector<size_t>& cand_idx,
    const std::vector<double>& u_cand,
    double u_min,
    double u_max,
    const std::vector<double>& sp_ref,
    const std::vector<double>& p_nz,
    uint32_t n_genes,
    int n_threads
) {
    const size_t n_cand = cand_idx.size();
    std::vector<double> b_stat(n_cand, 0.0);
    for (size_t j = 0; j < n_cand; ++j) {
        const size_t ci = cand_idx[j];
        const int64_t a = qr.X_tot.indptr[ci], b = qr.X_tot.indptr[ci + 1];
        double bs = 0.0;
        for (int64_t k = a; k < b; ++k) {
            double c = std::max(0.0, double(qr.X_tot.data[k]));
            uint32_t g = static_cast<uint32_t>(qr.X_tot.indices[k]);
            if (c > 0.0 && g < n_genes && sp_ref[g] > 0.0) {
                bs += c * sp_ref[g] / std::sqrt(std::max(1.0, c));
            }
        }
        b_stat[j] = bs;
    }

    constexpr int NG = 20;
    const double n_lo = std::max(5.0, u_min);
    const double n_hi = std::max(n_lo + 1.0, u_max);
    std::vector<double> nv_grid;
    nv_grid.reserve(NG);
    double prev_n = -1.0;
    for (int k = 0; k < NG; ++k) {
        double frac = double(k) / double(NG - 1);
        double nv = std::floor(n_lo * std::pow(n_hi / n_lo, frac) + 0.5);
        if (nv <= prev_n) continue;
        prev_n = nv;
        nv_grid.push_back(nv);
    }
    const size_t n_grid = nv_grid.size();
    std::vector<double> log_ng(n_grid), mu_ng(n_grid);
    const int gt_nt = std::max(1, std::min<int>(n_threads, static_cast<int>(n_grid)));
    (void)gt_nt;
    #pragma omp parallel for num_threads(gt_nt) schedule(static)
    for (size_t k = 0; k < n_grid; ++k) {
        log_ng[k] = std::log(nv_grid[k]);
        mu_ng[k] = exact_bhatt_mean(p_nz, nv_grid[k]);
    }

    std::vector<double> h2(n_cand, 0.0);
    for (size_t j = 0; j < n_cand; ++j) {
        double u = std::max(1.0, u_cand[j]);
        double lx = std::log(u);
        double mu_i = mu_ng.front();
        if (n_grid > 1) {
            if (lx >= log_ng.back()) mu_i = mu_ng.back();
            else if (lx > log_ng.front()) {
                auto it = std::upper_bound(log_ng.begin(), log_ng.end(), lx);
                size_t hi = static_cast<size_t>(it - log_ng.begin());
                size_t lo = hi - 1;
                double t = (lx - log_ng[lo]) / std::max(1e-12, log_ng[hi] - log_ng[lo]);
                mu_i = mu_ng[lo] + t * (mu_ng[hi] - mu_ng[lo]);
            }
        }
        h2[j] = std::max(0.0, 1.0 - b_stat[j] / std::max(1e-9, mu_i));
    }
    return h2;
}

// Stage 6b: Scale-invariant, zero-UMI-cutoff, dual-reference (p_bot & p_empty) depth-invariant
// Bhattacharyya/Hellinger 2D (h2, log10(u)) ambient-soup plateau refinement.
// Ties candidate lower-quartile profile p_bot directly to empirical empty-droplet RNA p_empty
// via symmetric h2_j = 0.5 * (h2(j, p_bot) + h2(j, p_empty)), preventing false removal of real
// small homogeneous cell populations distinct from ambient RNA while cleanly eliminating deep
// high-ambient snRNA soup plateaus.
static inline void refine_p_cell_ambient_bhatt(QuantResult& qr, uint32_t n_genes, int n_threads = 1) {
    const size_t n_cells = qr.obs_p_cell.size();
    if (n_cells < 70 || n_genes < 10 || qr.X_tot.indptr.size() != n_cells + 1) return;

    std::vector<size_t> cand_idx;
    cand_idx.reserve(n_cells / 4 + 16);
    std::vector<double> ep_sum(n_genes, 0.0);
    size_t n_empty = 0;
    double ep_tot = 0.0;
    for (size_t i = 0; i < n_cells; ++i) {
        if (qr.obs_p_cell[i] >= 0.5f) {
            cand_idx.push_back(i);
        } else {
            n_empty++;
            const int64_t a = qr.X_tot.indptr[i], b = qr.X_tot.indptr[i + 1];
            for (int64_t k = a; k < b; ++k) {
                uint32_t g = static_cast<uint32_t>(qr.X_tot.indices[k]);
                double v = std::max(0.0, double(qr.X_tot.data[k]));
                if (g < n_genes && v > 0.0) { ep_sum[g] += v; ep_tot += v; }
            }
        }
    }
    const size_t n_cand = cand_idx.size();
    if (n_cand < 40 || n_empty < 50 || ep_tot < 200.0) return;

    std::vector<double> sp_ep(n_genes, 0.0), p_ep_nz;
    p_ep_nz.reserve(n_genes);
    for (uint32_t g = 0; g < n_genes; ++g) {
        if (ep_sum[g] > 0.0) {
            double pg = ep_sum[g] / ep_tot;
            sp_ep[g] = std::sqrt(pg);
            p_ep_nz.push_back(pg);
        }
    }
    if (p_ep_nz.size() < 10) return;

    // 1. Exact candidate UMI totals and pooled lower-quartile reference profile p_bot
    std::vector<double> u_cand(n_cand, 0.0);
    std::vector<size_t> ord(n_cand);
    double u_min = 1e18, u_max = 0.0;
    for (size_t j = 0; j < n_cand; ++j) {
        const size_t ci = cand_idx[j];
        const int64_t a = qr.X_tot.indptr[ci], b = qr.X_tot.indptr[ci + 1];
        double u = 0.0;
        for (int64_t k = a; k < b; ++k) u += std::max(0.0, double(qr.X_tot.data[k]));
        u_cand[j] = u;
        ord[j] = j;
        if (u > 0.0) { u_min = std::min(u_min, u); u_max = std::max(u_max, u); }
    }
    if (u_max < 5.0 || u_min > u_max) return;

    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (u_cand[a] != u_cand[b]) return u_cand[a] < u_cand[b];
        return qr.obs_names[cand_idx[a]] < qr.obs_names[cand_idx[b]];
    });
    const size_t n_bot = std::max<size_t>(20, n_cand / 4);
    std::vector<double> bot_sum(n_genes, 0.0);
    double bot_tot = 0.0;
    for (size_t r = 0; r < n_bot; ++r) {
        const size_t ci = cand_idx[ord[r]];
        const int64_t a = qr.X_tot.indptr[ci], b = qr.X_tot.indptr[ci + 1];
        for (int64_t k = a; k < b; ++k) {
            uint32_t g = static_cast<uint32_t>(qr.X_tot.indices[k]);
            double v = std::max(0.0, double(qr.X_tot.data[k]));
            if (g < n_genes && v > 0.0) { bot_sum[g] += v; bot_tot += v; }
        }
    }
    if (bot_tot < 200.0) return;

    std::vector<double> sp_bot(n_genes, 0.0), p_bot_nz;
    p_bot_nz.reserve(n_genes);
    for (uint32_t g = 0; g < n_genes; ++g) {
        if (bot_sum[g] > 0.0) {
            double pg = bot_sum[g] / bot_tot;
            sp_bot[g] = std::sqrt(pg);
            p_bot_nz.push_back(pg);
        }
    }
    if (p_bot_nz.size() < 10) return;

    // 2. Symmetric dual-reference depth-invariant excess Hellinger divergence h2_j = 0.5*(h2_bot + h2_ep)
    auto h2_bot = compute_depth_invariant_h2(qr, cand_idx, u_cand, u_min, u_max, sp_bot, p_bot_nz, n_genes, n_threads);
    auto h2_ep  = compute_depth_invariant_h2(qr, cand_idx, u_cand, u_min, u_max, sp_ep,  p_ep_nz,  n_genes, n_threads);
    std::vector<double> h2(n_cand, 0.0), x(n_cand, 0.0);
    for (size_t j = 0; j < n_cand; ++j) {
        h2[j] = 0.5 * (h2_bot[j] + h2_ep[j]);
        x[j] = std::log10(std::max(1.0, u_cand[j]));
    }

    // 3. Deterministic 2-component equal-variance diagonal Gaussian EM on (h2, log10(u))
    auto quantile_val = [](std::vector<double> v, double q) -> double {
        std::sort(v.begin(), v.end());
        double pos = std::clamp(q, 0.0, 1.0) * double(v.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = std::min(v.size() - 1, lo + 1);
        return v[lo] + (pos - double(lo)) * (v[hi] - v[lo]);
    };
    double mb0 = quantile_val(h2, 0.25);
    double mb1 = std::max(mb0 + 0.02, quantile_val(h2, 0.75));
    double mx0 = quantile_val(x, 0.25);
    double mx1 = quantile_val(x, 0.75);
    double mean_b = 0.0, mean_x = 0.0;
    for (size_t j = 0; j < n_cand; ++j) { mean_b += h2[j]; mean_x += x[j]; }
    mean_b /= double(n_cand); mean_x /= double(n_cand);
    double var_b = 0.0, var_x = 0.0;
    for (size_t j = 0; j < n_cand; ++j) {
        double db = h2[j] - mean_b, dx = x[j] - mean_x;
        var_b += db * db; var_x += dx * dx;
    }
    double sb = std::max(0.015, 0.5 * std::sqrt(var_b / double(n_cand)));
    double sx = std::max(0.08, 0.5 * std::sqrt(var_x / double(n_cand)));
    double pi1 = 0.5;
    std::vector<double> r1(n_cand, 0.5);

    for (int it = 0; it < 50; ++it) {
        const double inv_b2 = 1.0 / std::max(1e-6, sb * sb);
        const double inv_x2 = 1.0 / std::max(1e-4, sx * sx);
        const double lp0 = std::log(std::max(1e-6, 1.0 - pi1));
        const double lp1 = std::log(std::max(1e-6, pi1));
        double w0 = 0.0, w1 = 0.0, nb0 = 0.0, nb1 = 0.0, nx0 = 0.0, nx1 = 0.0;
        for (size_t j = 0; j < n_cand; ++j) {
            double db0 = h2[j] - mb0, dx0 = x[j] - mx0;
            double db1 = h2[j] - mb1, dx1 = x[j] - mx1;
            double ll0 = lp0 - 0.5 * (db0 * db0 * inv_b2 + dx0 * dx0 * inv_x2);
            double ll1 = lp1 - 0.5 * (db1 * db1 * inv_b2 + dx1 * dx1 * inv_x2);
            double p1j = 1.0 / (1.0 + std::exp(std::clamp(ll0 - ll1, -50.0, 50.0)));
            double p0j = 1.0 - p1j;
            r1[j] = p1j;
            w0 += p0j; w1 += p1j;
            nb0 += p0j * h2[j]; nb1 += p1j * h2[j];
            nx0 += p0j * x[j];  nx1 += p1j * x[j];
        }
        w0 = std::max(1e-6, w0); w1 = std::max(1e-6, w1);
        pi1 = std::clamp(w1 / double(n_cand), 1e-4, 1.0 - 1e-4);
        double mb0_n = nb0 / w0, mb1_n = nb1 / w1;
        double mx0_n = nx0 / w0, mx1_n = nx1 / w1;
        if (mb0_n > mb1_n) {
            std::swap(mb0_n, mb1_n);
            std::swap(mx0_n, mx1_n);
            pi1 = 1.0 - pi1;
            for (size_t j = 0; j < n_cand; ++j) r1[j] = 1.0 - r1[j];
        }
        const double delta = std::abs(mb0_n - mb0) + std::abs(mb1_n - mb1)
                           + std::abs(mx0_n - mx0) + std::abs(mx1_n - mx1);
        mb0 = mb0_n; mb1 = mb1_n; mx0 = mx0_n; mx1 = mx1_n;
        double vb = 0.0, vx = 0.0;
        for (size_t j = 0; j < n_cand; ++j) {
            double p1j = r1[j], p0j = 1.0 - p1j;
            double db0 = h2[j] - mb0, db1 = h2[j] - mb1;
            double dx0 = x[j] - mx0,  dx1 = x[j] - mx1;
            vb += p0j * db0 * db0 + p1j * db1 * db1;
            vx += p0j * dx0 * dx0 + p1j * dx1 * dx1;
        }
        sb = std::max(0.012, std::sqrt(std::max(1e-6, vb / double(n_cand))));
        sx = std::max(0.08,  std::sqrt(std::max(1e-4, vx / double(n_cand))));
        if (delta < 1e-6) break;
    }

    // 4. Strictly dimensionless first-order ambient-plateau contrast weight w_amb in [0, 1]
    const double rho = mb0 / std::max(1e-6, mb1);
    const double d_bc = std::max(0.0, (mb1 - mb0) / sb);
    const double d_x = std::max(0.0, (mx1 - mx0) / sx);
    const double c_ratio = std::max(0.0, (1.0 - rho) / (1.0 + rho));
    const double w_amb = c_ratio
                       * (1.0 - std::exp(-0.5 * d_x * d_x))
                       * (1.0 - std::exp(-0.125 * d_bc * d_bc));

    int64_t new_called = 0;
    for (size_t j = 0; j < n_cand; ++j) {
        const size_t ci = cand_idx[j];
        const double p_non_soup = 1.0 - (1.0 - r1[j]) * w_amb;
        const double p_new = std::min(double(qr.obs_p_cell[ci]), p_non_soup);
        qr.obs_p_cell[ci] = static_cast<float>(p_new);
        qr.obs_is_cell[ci] = (p_new >= 0.5) ? 1 : 0;
        new_called += qr.obs_is_cell[ci];
    }
    qr.n_cells_called = new_called;
}

static inline QuantResult run_native_quantification(
    MolAccumulator& acc,
    uint32_t n_genes,
    uint32_t n_txs,
    bool apply_renyi2,
    const std::unordered_set<std::string>* whitelist,
    bool allow_indel_umi,
    int nt,
    bool compute_isoforms = false
) {
    (void)nt;
    double t0 = omp_get_wtime();
    QuantResult qr;
    acc.finalize_writes();
    qr.used_disk_spill = acc.spilled;
    qr.X_tot.n_cols = qr.X_spl.n_cols = qr.X_uns.n_cols = qr.X_amb.n_cols = n_genes;
    if (compute_isoforms) qr.X_iso.n_cols = n_txs;
    if (acc.total_recs == 0) return qr;

    // 1. Inspect barcode & UMI length heterogeneity (only build indel deletion maps if variable-length exists!)
    size_t min_cb_len = SIZE_MAX, max_cb_len = 0;
    for (const auto& [pk, cnt] : acc.cb_counts) {
        (void)cnt;
        size_t l = packed_dna_len(pk, acc.cb_fallback_pool);
        if (l < min_cb_len) min_cb_len = l;
        if (l > max_cb_len) max_cb_len = l;
    }
    const bool has_varlen_cb = allow_indel_umi && (min_cb_len != max_cb_len);
    const bool has_umi = (acc.umi_n_obs > 0);
    const bool has_varlen_umi = allow_indel_umi && has_umi && (acc.min_umi_len != acc.max_umi_len);

    // Exact nucleotide-composition Rényi-2 effective UMI diversity M_eff = (1 / sum_b p_b^2)^L_umi
    double m_eff = 0.0;
    if (has_umi) {
        double tot_b = double(acc.umi_base_cnt[0] + acc.umi_base_cnt[1] + acc.umi_base_cnt[2] + acc.umi_base_cnt[3]);
        double avg_l = double(acc.umi_len_sum) / double(acc.umi_n_obs);
        if (tot_b > 0.0 && avg_l >= 1.0) {
            double p2 = 0.0;
            for (int b = 0; b < 4; ++b) {
                double pb = double(acc.umi_base_cnt[b]) / tot_b;
                p2 += pb * pb;
            }
            if (p2 > 0.0) m_eff = std::pow(1.0 / p2, std::min(avg_l, 20.0));
        }
    }
    qr.umi_m_eff = m_eff;

    // 2. Compact Global Barcode Error Correction (2-bit packed uint64_t neighbour probing -> ~24 B/parent CB!)
    std::unordered_map<uint64_t, uint64_t> cb_remap; // raw cb_pk -> corrected cb_pk (only entries that changed!)
    int64_t n_bc_merged = 0;

    if (whitelist && !whitelist->empty()) {
        std::unordered_set<uint64_t> wl_u64;
        wl_u64.reserve(whitelist->size() * 2);
        std::unordered_set<std::string> wl_str;
        for (const auto& w : *whitelist) {
            uint64_t pk = 0;
            if (pack_dna_inline(w, pk)) wl_u64.insert(pk);
            else wl_str.insert(w);
        }
        for (const auto& [pk, cnt] : acc.cb_counts) {
            (void)cnt;
            if ((pk >> 63) == 0) {
                if (wl_u64.count(pk)) continue;
                uint64_t hit = 0; unsigned matches = 0;
                size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                for (size_t i = 0; i < L && matches < 2; ++i) {
                    uint64_t sh = 2ULL * i;
                    for (uint64_t d = 1; d <= 3; ++d) {
                        uint64_t nb = pk ^ (d << sh);
                        if (wl_u64.count(nb)) { hit = nb; if (++matches > 1) break; }
                    }
                }
                if (matches == 1) { cb_remap[pk] = hit; n_bc_merged++; }
            } else {
                const std::string s = acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
                if (whitelist->count(s)) continue;
                static constexpr char ACGT[4] = {'A', 'C', 'G', 'T'};
                std::string tmp = s, hit; unsigned matches = 0;
                for (size_t i = 0; i < s.size() && matches < 2; ++i) {
                    char orig = s[i];
                    for (char b : ACGT) {
                        if (b == orig) continue;
                        tmp[i] = b;
                        if (whitelist->count(tmp)) {
                            hit = tmp;
                            if (++matches > 1) break;
                        }
                    }
                    tmp[i] = orig;
                }
                if (matches == 1) { cb_remap[pk] = acc.encode_cb(hit); n_bc_merged++; }
            }
        }
    } else if (acc.cb_counts.size() >= 2) {
        // Whitelist-free shared-(gene, UMI) edit-1 deconvolution using 2-bit packed uint64_t probing!
        std::vector<std::pair<uint64_t, uint64_t>> cb_list(acc.cb_counts.begin(), acc.cb_counts.end());
        std::sort(cb_list.begin(), cb_list.end(), [&](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return packed_dna_str(a.first, acc.cb_fallback_pool) < packed_dna_str(b.first, acc.cb_fallback_pool);
        });

        // Build compact parent set (cb_counts >= 10 reads)
        std::unordered_map<uint64_t, uint64_t> parent_u64; // parent cb_pk -> read count
        parent_u64.reserve(cb_list.size() / 4 + 64);
        std::unordered_map<std::string, uint64_t> parent_str;
        // Optional indel deletion map ONLY when variable-length barcodes exist!
        std::unordered_map<uint64_t, std::vector<uint64_t>> parent_del1;
        for (const auto& [pk, cnt] : cb_list) {
            if (cnt < 10) break;
            if ((pk >> 63) == 0) {
                parent_u64[pk] = cnt;
                if (has_varlen_cb) {
                    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                    if (L > 2) {
                        for (size_t i = 0; i < L; ++i) parent_del1[del1_u64(pk, i, L)].push_back(pk);
                    }
                }
            } else {
                parent_str[acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)]] = pk;
            }
        }

        if (!parent_u64.empty() || !parent_str.empty()) {
            // Find which children actually have >= 1 candidate parent (usually a small subset!)
            // and which parents actually need their (g_eq, umi) set collected for LBF scoring!
            std::unordered_map<uint64_t, std::vector<uint64_t>> child_cands;
            for (const auto& [pk, n_c] : cb_list) {
                std::vector<uint64_t> cands;
                if ((pk >> 63) == 0) {
                    size_t L = static_cast<size_t>((pk >> 58) & 31ULL);
                    for_each_sub1_u64(pk, [&](uint64_t nb) {
                        auto it = parent_u64.find(nb);
                        if (it != parent_u64.end() && it->second > n_c) cands.push_back(nb);
                    });
                    if (has_varlen_cb) {
                        // Child is 1 base shorter than parent (deletion in child)
                        auto itd = parent_del1.find(pk);
                        if (itd != parent_del1.end()) {
                            for (uint64_t ppk : itd->second) if (parent_u64[ppk] > n_c) cands.push_back(ppk);
                        }
                        // Child is 1 base longer than parent (insertion in child)
                        if (L > 2) {
                            for (size_t i = 0; i < L; ++i) {
                                uint64_t dp = del1_u64(pk, i, L);
                                auto it = parent_u64.find(dp);
                                if (it != parent_u64.end() && it->second > n_c) cands.push_back(dp);
                            }
                        }
                    }
                } else {
                    const std::string& s = acc.cb_fallback_pool[static_cast<size_t>(pk & 0x7FFFFFFFFFFFFFFFULL)];
                    static constexpr char ACGT[4] = {'A', 'C', 'G', 'T'};
                    std::string tmp = s;
                    for (size_t i = 0; i < s.size(); ++i) {
                        char orig = s[i];
                        for (char b : ACGT) {
                            if (b == orig) continue;
                            tmp[i] = b;
                            uint64_t npk = 0;
                            if (pack_dna_inline(tmp, npk)) {
                                auto it = parent_u64.find(npk);
                                if (it != parent_u64.end() && it->second > n_c) cands.push_back(npk);
                            } else {
                                auto it = parent_str.find(tmp);
                                if (it != parent_str.end() && acc.cb_counts[it->second] > n_c) cands.push_back(it->second);
                            }
                        }
                        tmp[i] = orig;
                    }
                }
                if (!cands.empty()) {
                    std::sort(cands.begin(), cands.end());
                    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
                    if (has_umi) {
                            }
                    child_cands.emplace(pk, std::move(cands));
                }
            }

            // Collect exact content-hashed (gene_eq_hash, umi_hash) molecules for error-child barcodes first
            // (tiny set), then retain only matching hashes for candidate parents in one streaming pass:
            // 100% exact shared-molecule recall, 100% order- and thread-invariant, and strictly bounded RAM!
            std::vector<uint64_t> gene_eq_hash(acc.gene_eq_pool.size(), 0);
            for (size_t gi = 0; gi < acc.gene_eq_pool.size(); ++gi) {
                gene_eq_hash[gi] = static_cast<uint64_t>(VecU32Hash{}(acc.gene_eq_pool[gi]));
            }
            std::unordered_map<uint64_t, std::vector<uint64_t>> child_mols;
            std::unordered_map<uint64_t, std::vector<uint64_t>> parent_mols;
            uint64_t n_genes_obs = 1;
            if (has_umi && !child_cands.empty()) {
                std::unordered_set<uint64_t> parent_cbs;
                parent_cbs.reserve(child_cands.size() * 2);
                for (const auto& [cpk, cands] : child_cands)
                    for (uint64_t ppk : cands) parent_cbs.insert(ppk);

                child_mols.reserve(child_cands.size() * 2);
                std::unordered_set<uint64_t> child_mol_set;
                std::unordered_set<uint32_t> obs_genes;
                std::vector<PackedRec> sbuf;

                for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                    acc.read_raw_shard(sh, sbuf);
                    for (const auto& rec : sbuf) {
                        if (obs_genes.size() < 200000) obs_genes.insert(rec.g_eq_id);
                        if (child_cands.count(rec.cb_pk)) {
                            uint64_t u_h = ((rec.umi_pk >> 63) == 0)
                                ? q_mix64(rec.umi_pk)
                                : q_fnv1a(acc.umi_fallback_pool[static_cast<size_t>(rec.umi_pk & 0x7FFFFFFFFFFFFFFFULL)]);
                            uint64_t mh = q_mix64(gene_eq_hash[rec.g_eq_id] ^ u_h);
                            child_mols[rec.cb_pk].push_back(mh);
                            child_mol_set.insert(mh);
                        }
                    }
                }
                n_genes_obs = std::max<uint64_t>(100ULL, obs_genes.size());
                for (auto& [k_cb, mv] : child_mols) {
                    std::sort(mv.begin(), mv.end());
                    mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
                }

                if (!child_mol_set.empty()) {
                    parent_mols.reserve(parent_cbs.size() * 2);
                    for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                        acc.read_raw_shard(sh, sbuf);
                        for (const auto& rec : sbuf) {
                            if (parent_cbs.count(rec.cb_pk)) {
                                uint64_t u_h = ((rec.umi_pk >> 63) == 0)
                                    ? q_mix64(rec.umi_pk)
                                    : q_fnv1a(acc.umi_fallback_pool[static_cast<size_t>(rec.umi_pk & 0x7FFFFFFFFFFFFFFFULL)]);
                                uint64_t mh = q_mix64(gene_eq_hash[rec.g_eq_id] ^ u_h);
                                if (child_mol_set.count(mh)) parent_mols[rec.cb_pk].push_back(mh);
                            }
                        }
                    }
                    for (auto& [k_cb, mv] : parent_mols) {
                        std::sort(mv.begin(), mv.end());
                        mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
                    }
                }
            }
            const double m_space = std::max(1000.0, m_eff);
            const double p_rand_scale = 1.0 / (double(n_genes_obs) * m_space);

            std::unordered_map<uint64_t, uint64_t> direct_parent;
            direct_parent.reserve(child_cands.size() * 2);
            for (const auto& [pk, cands] : child_cands) {
                uint64_t n_c = acc.cb_counts[pk];
                if (!has_umi) {
                    if (n_c == 1) {
                        uint64_t best_n = 0, best_p = pk;
                        for (uint64_t ppk : cands) {
                            uint64_t np = acc.cb_counts[ppk];
                            if (np >= 500 && (np > best_n || (np == best_n && packed_dna_str(ppk, acc.cb_fallback_pool) < packed_dna_str(best_p, acc.cb_fallback_pool)))) {
                                best_n = np; best_p = ppk;
                            }
                        }
                        if (best_p != pk) direct_parent[pk] = best_p;
                    }
                    continue;
                }
                auto it_cm = child_mols.find(pk);
                if (it_cm == child_mols.end() || it_cm->second.empty()) continue;
                const auto& cm = it_cm->second;
                uint64_t best_p = pk;
                double best_lbf = 0.0;
                for (uint64_t ppk : cands) {
                    size_t ov = 0;
                    auto it_pm = parent_mols.find(ppk);
                    if (it_pm != parent_mols.end()) {
                        const auto& pm = it_pm->second;
                        size_t ia = 0, ib = 0;
                        while (ia < cm.size() && ib < pm.size()) {
                            if (cm[ia] == pm[ib]) { ov++; ia++; ib++; }
                            else if (cm[ia] < pm[ib]) ia++;
                            else ib++;
                        }
                    }
                    size_t non_ov = cm.size() - ov;
                    double p_rand = std::min(0.5, std::max(1e-12, double(acc.cb_counts[ppk]) * p_rand_scale));
                    double lbf_mol = (ov > 0)
                        ? (double(ov) * (-std::log(p_rand)) - 1.5 * double(non_ov))
                        : -std::min(15.0, 4.0 * double(cm.size()));
                    double lbf_prior = std::log(std::max(1e-6, double(acc.cb_counts[ppk]) / std::max(1.0, 20.0 * double(n_c))));
                    double lbf = lbf_prior + lbf_mol;
                    if (lbf > best_lbf || (std::abs(lbf - best_lbf) <= 1e-12 && best_p != pk &&
                        packed_dna_str(ppk, acc.cb_fallback_pool) < packed_dna_str(best_p, acc.cb_fallback_pool))) {
                        best_lbf = lbf; best_p = ppk;
                    }
                }
                if (best_p != pk) direct_parent[pk] = best_p;
            }
            // Path compression to root parent
            for (const auto& [pk, p0] : direct_parent) {
                uint64_t cur = p0;
                for (int hop = 0; hop < 8; ++hop) {
                    auto it = direct_parent.find(cur);
                    if (it == direct_parent.end()) break;
                    cur = it->second;
                }
                if (cur != pk) { cb_remap[pk] = cur; n_bc_merged++; }
            }
        }
    }
    qr.n_bc_merged = n_bc_merged;

    // 3. Repartition records by CORRECTED barcode shard (if spilled -> 32 clean corrected spill shards; if in-memory -> 32 in-memory vectors!)
    std::vector<PackedRec> corr_mem[MolAccumulator::N_SHARDS];
    std::string corr_paths[MolAccumulator::N_SHARDS];
    uint64_t corr_disk_recs[MolAccumulator::N_SHARDS] = {0};
    auto cleanup_corr = [&]() {
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
            if (!corr_paths[sh].empty()) { std::remove(corr_paths[sh].c_str()); corr_paths[sh].clear(); }
        }
    };

    constexpr size_t CAV_MAX_C = 128;
    const size_t umi_mode_len = has_umi
        ? std::min<size_t>(20, std::max<size_t>(1, static_cast<size_t>(std::llround(double(acc.umi_len_sum) / double(acc.umi_n_obs)))))
        : 0;
    const double unsat_cut = std::max(2.0, 0.002 * m_eff);
    struct ThreadUmiStats {
        uint64_t pos_cnt[20][4]{};
        uint64_t pos_tot[20]{};
        uint64_t pcr_unsat[CAV_MAX_C + 1]{};
        uint64_t pcr_all[CAV_MAX_C + 1]{};
    };
    const int n_th_slots = std::max(1, (nt > 0) ? nt : omp_get_max_threads());
    std::vector<ThreadUmiStats> tls_ustats(static_cast<size_t>(n_th_slots));

    try {
        if (!acc.spilled) {
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                for (auto& rec : acc.shard_bufs[sh]) {
                    auto it = cb_remap.find(rec.cb_pk);
                    if (it != cb_remap.end()) rec.cb_pk = it->second;
                    uint32_t dsh = acc.shard_for(rec.cb_pk);
                    corr_mem[dsh].push_back(rec);
                }
                std::vector<PackedRec>().swap(acc.shard_bufs[sh]);
            }
        } else {
            struct CorrFileGuard {
                FILE* fps[MolAccumulator::N_SHARDS] = {nullptr};
                ~CorrFileGuard() {
                    for (uint32_t i = 0; i < MolAccumulator::N_SHARDS; ++i)
                        if (fps[i]) { std::fclose(fps[i]); fps[i] = nullptr; }
                }
            } cg;
            std::vector<PackedRec> cbufs[MolAccumulator::N_SHARDS];
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                corr_paths[sh] = acc.spill_prefix + "_c" + std::to_string(sh) + ".bin";
                cg.fps[sh] = std::fopen(corr_paths[sh].c_str(), "wb");
                if (!cg.fps[sh]) throw std::runtime_error("Cannot open corrected spill shard: " + corr_paths[sh]);
                cbufs[sh].reserve(4096);
            }
            std::vector<PackedRec> sbuf;
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                acc.read_raw_shard(sh, sbuf);
                if (!acc.shard_paths[sh].empty()) { std::remove(acc.shard_paths[sh].c_str()); acc.shard_paths[sh].clear(); }
                for (auto& rec : sbuf) {
                    auto it = cb_remap.find(rec.cb_pk);
                    if (it != cb_remap.end()) rec.cb_pk = it->second;
                    uint32_t dsh = acc.shard_for(rec.cb_pk);
                    cbufs[dsh].push_back(rec);
                    if (cbufs[dsh].size() >= 4096) {
                        if (std::fwrite(cbufs[dsh].data(), sizeof(PackedRec), cbufs[dsh].size(), cg.fps[dsh]) != cbufs[dsh].size())
                            throw std::runtime_error("Disk write error writing corrected spill shard");
                        corr_disk_recs[dsh] += cbufs[dsh].size();
                        cbufs[dsh].clear();
                    }
                }
            }
            for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
                if (!cbufs[sh].empty()) {
                    if (std::fwrite(cbufs[sh].data(), sizeof(PackedRec), cbufs[sh].size(), cg.fps[sh]) != cbufs[sh].size())
                        throw std::runtime_error("Disk write error flushing corrected spill shard");
                    corr_disk_recs[sh] += cbufs[sh].size();
                    cbufs[sh].clear();
                }
                FILE* fp_c = cg.fps[sh]; cg.fps[sh] = nullptr;
                if (std::fclose(fp_c) != 0) throw std::runtime_error("Failed closing corrected spill shard");
            }
        }
        // Free global maps before bucket-by-bucket quantification to keep RAM minimal!
        cb_remap.clear();
        acc.cb_counts.clear();

        // 4. Bucket-by-Bucket Parallel Per-Cell UMI Dedup + SQUAREM EM + Direct CSR Assembly!
        //    Only 1/32nd of cells reside in RAM at any instant!
        qr.X_tot.n_cols = n_genes; qr.X_tot.indptr.push_back(0);
        qr.X_spl.n_cols = n_genes; qr.X_spl.indptr.push_back(0);
        qr.X_uns.n_cols = n_genes; qr.X_uns.indptr.push_back(0);
        qr.X_amb.n_cols = n_genes; qr.X_amb.indptr.push_back(0);
        if (compute_isoforms) { qr.X_iso.n_cols = n_txs; qr.X_iso.indptr.push_back(0); }

        struct CellOut {
            std::string name;
            int64_t n_reads = 0;
            float tot_umis = 0.0f, spl_frac = 0.0f, uns_frac = 0.0f, mean_pep = 0.0f;
            std::vector<std::pair<uint32_t, float>> tot, spl, uns, amb, iso;
        };

        std::vector<PackedRec> b_recs;
        for (uint32_t sh = 0; sh < MolAccumulator::N_SHARDS; ++sh) {
            if (!acc.spilled) {
                b_recs.swap(corr_mem[sh]);
            } else {
                b_recs.clear();
                if (corr_disk_recs[sh] > 0) {
                    FILE* f = std::fopen(corr_paths[sh].c_str(), "rb");
                    if (!f) throw std::runtime_error("Cannot open corrected spill shard for read: " + corr_paths[sh]);
                    std::fseek(f, 0, SEEK_END);
                    long sz = std::ftell(f);
                    std::fseek(f, 0, SEEK_SET);
                    size_t n = (sz > 0) ? (static_cast<size_t>(sz) / sizeof(PackedRec)) : 0;
                    b_recs.resize(n);
                    if (n && std::fread(b_recs.data(), sizeof(PackedRec), n, f) != n) {
                        std::fclose(f);
                        throw std::runtime_error("Truncated corrected spill shard read");
                    }
                    std::fclose(f);
                }
                if (!corr_paths[sh].empty()) { std::remove(corr_paths[sh].c_str()); corr_paths[sh].clear(); }
            }
            if (b_recs.empty()) continue;

            // Group shard records by cb_pk (using 64-bit size_t indices -> zero uint32_t wrap!)
            std::unordered_map<uint64_t, std::vector<size_t>> by_cb;
            for (size_t i = 0; i < b_recs.size(); ++i) by_cb[b_recs[i].cb_pk].push_back(i);
            std::vector<std::pair<std::string, uint64_t>> shard_cbs;
            shard_cbs.reserve(by_cb.size());
            for (const auto& [pk, _] : by_cb) shard_cbs.push_back({packed_dna_str(pk, acc.cb_fallback_pool), pk});
            std::sort(shard_cbs.begin(), shard_cbs.end());

            const size_t n_sh_cells = shard_cbs.size();
            std::vector<CellOut> sh_outs(n_sh_cells);

            #pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
            for (size_t ci = 0; ci < n_sh_cells; ++ci) {
                CellOut& co = sh_outs[ci];
                co.name = shard_cbs[ci].first;
                const auto& ridxs = by_cb.at(shard_cbs[ci].second);
                co.n_reads = static_cast<int64_t>(ridxs.size());
                double pep_sum = 0.0;
                for (size_t ri : ridxs) pep_sum += b_recs[ri].pep;
                co.mean_pep = static_cast<float>(pep_sum / std::max<size_t>(1, ridxs.size()));

                struct MolEqKey {
                    std::vector<uint32_t> genes;
                    std::vector<uint8_t> layers;  // per-gene layer: 0=spliced, 1=unspliced, 2=ambiguous
                    std::vector<uint8_t> weights; // quantized 1..255 relative weight (empty => all 1.0)
                    bool operator==(const MolEqKey& o) const { return genes == o.genes && layers == o.layers && weights == o.weights; }
                };
                struct MolEqHash {
                    size_t operator()(const MolEqKey& k) const noexcept {
                        uint64_t h = 0xcbf29ce484222325ULL;
                        for (uint32_t x : k.genes) { h ^= x; h *= 0x100000001b3ULL; }
                        h ^= 0x9e3779b97f4a7c15ULL;
                        for (uint8_t x : k.layers) { h ^= x; h *= 0x100000001b3ULL; }
                        for (uint8_t x : k.weights) { h ^= x; h *= 0x100000001b3ULL; }
                        return static_cast<size_t>(h);
                    }
                };
                std::unordered_map<MolEqKey, double, MolEqHash> eq_tot;
                std::unordered_map<std::vector<uint32_t>, double, VecU32Hash> eq_tx;

                auto mask_to_layer = [](uint8_t mk) -> uint8_t {
                    bool hs = (mk & 1u) != 0, hu = (mk & 2u) != 0;
                    if (hs && !hu) return 0;
                    if (hu && !hs) return 1;
                    return 2;
                };

                if (!has_umi) {
                    for (size_t ri : ridxs) {
                        const auto& rec = b_recs[ri];
                        const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                        const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                        MolEqKey mk;
                        mk.genes = gv;
                        if (gv.size() == 1 || meta.masks.empty()) {
                            mk.layers.assign(gv.size(), static_cast<uint8_t>(std::min<uint32_t>(2, rec.status)));
                        } else {
                            mk.layers.resize(gv.size());
                            for (size_t j = 0; j < gv.size(); ++j) mk.layers[j] = mask_to_layer(meta.masks[j]);
                        }
                        if (gv.size() > 1 && !meta.weights.empty()) mk.weights = meta.weights;
                        eq_tot[std::move(mk)] += 1.0;
                        if (compute_isoforms && rec.t_eq_id != UINT32_MAX) eq_tx[acc.tx_eq_pool[rec.t_eq_id]] += 1.0;
                    }
                } else {
                    std::unordered_map<uint64_t, std::vector<size_t>> by_umi;
                    by_umi.reserve(ridxs.size());
                    for (size_t ri : ridxs) by_umi[b_recs[ri].umi_pk].push_back(ri);

                    struct PreMol {
                        uint64_t umi_pk;
                        uint32_t orig_cnt;
                        std::vector<uint32_t> g_union;
                        std::vector<size_t> rec_ids;
                    };
                    std::vector<PreMol> pre_mols;
                    pre_mols.reserve(by_umi.size());
                    for (auto& [upk, u_recs] : by_umi) {
                        if (u_recs.size() == 1) {
                            pre_mols.push_back({upk, 1, acc.gene_eq_pool[b_recs[u_recs[0]].g_eq_id], std::move(u_recs)});
                            continue;
                        }
                        std::sort(u_recs.begin(), u_recs.end(), [&](size_t a, size_t b) {
                            const auto& ga = acc.gene_eq_pool[b_recs[a].g_eq_id];
                            const auto& gb = acc.gene_eq_pool[b_recs[b].g_eq_id];
                            if (ga != gb) return ga < gb;
                            return b_recs[a].status < b_recs[b].status;
                        });
                        std::vector<std::pair<std::vector<uint32_t>, std::vector<size_t>>> comps;
                        for (size_t ri : u_recs) {
                            const auto& gv = acc.gene_eq_pool[b_recs[ri].g_eq_id];
                            std::vector<size_t> hit_idx;
                            for (size_t k = 0; k < comps.size(); ++k) {
                                const auto& cg = comps[k].first;
                                bool ov = false;
                                size_t ia = 0, ib = 0;
                                while (ia < gv.size() && ib < cg.size()) {
                                    if (gv[ia] == cg[ib]) { ov = true; break; }
                                    if (gv[ia] < cg[ib]) ia++; else ib++;
                                }
                                if (ov) hit_idx.push_back(k);
                            }
                            if (hit_idx.empty()) comps.push_back({gv, {ri}});
                            else {
                                size_t b0 = hit_idx[0];
                                auto& bg = comps[b0].first; auto& br = comps[b0].second;
                                bg.insert(bg.end(), gv.begin(), gv.end());
                                br.push_back(ri);
                                for (size_t hi = hit_idx.size(); hi-- > 1; ) {
                                    size_t k = hit_idx[hi];
                                    bg.insert(bg.end(), comps[k].first.begin(), comps[k].first.end());
                                    br.insert(br.end(), comps[k].second.begin(), comps[k].second.end());
                                    comps.erase(comps.begin() + k);
                                }
                                std::sort(bg.begin(), bg.end());
                                bg.erase(std::unique(bg.begin(), bg.end()), bg.end());
                            }
                        }
                        for (auto& [cg, cr] : comps) pre_mols.push_back({upk, static_cast<uint32_t>(cr.size()), std::move(cg), std::move(cr)});
                    }

                    constexpr uint64_t FB_MASK = 0x7FFFFFFFFFFFFFFFULL;
                    auto umi_cmp = [&](uint64_t a, uint64_t b) -> int {
                        if (a == b) return 0;
                        const bool fa = (a >> 63) != 0, fb = (b >> 63) != 0;
                        if (fa != fb) return fa ? 1 : -1;
                        if (!fa) return (a < b) ? -1 : 1;
                        return acc.umi_fallback_pool[static_cast<size_t>(a & FB_MASK)].compare(
                            acc.umi_fallback_pool[static_cast<size_t>(b & FB_MASK)]
                        );
                    };

                    std::sort(pre_mols.begin(), pre_mols.end(), [&](const PreMol& a, const PreMol& b) {
                        if (a.orig_cnt != b.orig_cnt) return a.orig_cnt > b.orig_cnt;
                        if (int c = umi_cmp(a.umi_pk, b.umi_pk); c != 0) return c < 0;
                        return a.g_union < b.g_union;
                    });

                    // Compact 2-bit packed uint64_t directional UMI deduplication (~24 B/mol instead of 3.3 KB/mol!)
                    struct MolCluster {
                        uint64_t rep_umi;
                        uint32_t orig_cnt;
                        std::vector<uint32_t> g_union;
                        std::vector<size_t> rec_ids;
                    };
                    std::vector<MolCluster> mols;
                    mols.reserve(pre_mols.size());
                    std::unordered_map<uint64_t, std::vector<uint32_t>> umi_u64_idx;
                    umi_u64_idx.reserve(pre_mols.size() * 2 + 16);
                    std::unordered_map<uint64_t, std::vector<uint32_t>> umi_del1_idx;
                    if (has_varlen_umi) umi_del1_idx.reserve(pre_mols.size() * 4 + 16);

                    bool has_fallback_umi = false;
                    for (const auto& pm : pre_mols) {
                        if ((pm.umi_pk >> 63) != 0) { has_fallback_umi = true; break; }
                    }
                    std::unordered_map<std::string, std::vector<uint32_t>> umi_str_idx;
                    std::unordered_map<std::string, std::vector<uint32_t>> umi_str_del1_idx;
                    if (has_fallback_umi) {
                        umi_str_idx.reserve(pre_mols.size() * 2 + 16);
                        if (has_varlen_umi) umi_str_del1_idx.reserve(pre_mols.size() * 4 + 16);
                    }

                    std::vector<uint32_t> cand_mids;
                    for (auto& pm : pre_mols) {
                        cand_mids.clear();
                        if ((pm.umi_pk >> 63) == 0) {
                            size_t L = static_cast<size_t>((pm.umi_pk >> 58) & 31ULL);
                            if (L > 0) {
                                for_each_sub1_u64(pm.umi_pk, [&](uint64_t nb) {
                                    auto it = umi_u64_idx.find(nb);
                                    if (it != umi_u64_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                });
                                if (has_varlen_umi) {
                                    auto itd = umi_del1_idx.find(pm.umi_pk);
                                    if (itd != umi_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    if (L > 1) {
                                        for (size_t i = 0; i < L; ++i) {
                                            auto it = umi_u64_idx.find(del1_u64(pm.umi_pk, i, L));
                                            if (it != umi_u64_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                        }
                                    }
                                }
                                if (has_fallback_umi) {
                                    std::string us = unpack_dna_inline(pm.umi_pk);
                                    std::string tmp = us;
                                    for (size_t i = 0; i < L; ++i) {
                                        char orig = us[i];
                                        tmp[i] = 'N';
                                        auto it = umi_str_idx.find(tmp);
                                        if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                        tmp[i] = orig;
                                    }
                                    if (has_varlen_umi) {
                                        auto itd = umi_str_del1_idx.find(us);
                                        if (itd != umi_str_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    }
                                }
                            }
                        } else {
                            const std::string& us = acc.umi_fallback_pool[static_cast<size_t>(pm.umi_pk & 0x7FFFFFFFFFFFFFFFULL)];
                            size_t L = us.size();
                            if (L > 0) {
                                static constexpr char BASES[5] = {'A', 'C', 'G', 'T', 'N'};
                                std::string tmp = us;
                                for (size_t i = 0; i < L; ++i) {
                                    char orig = us[i];
                                    for (char alt : BASES) {
                                        if (alt == orig) continue;
                                        tmp[i] = alt;
                                        auto it = umi_str_idx.find(tmp);
                                        if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                        uint64_t pk_nb = 0;
                                        if (L <= 28 && pack_dna_inline(tmp, pk_nb)) {
                                            auto it64 = umi_u64_idx.find(pk_nb);
                                            if (it64 != umi_u64_idx.end()) cand_mids.insert(cand_mids.end(), it64->second.begin(), it64->second.end());
                                        }
                                    }
                                    tmp[i] = orig;
                                }
                                if (has_varlen_umi) {
                                    auto itd = umi_str_del1_idx.find(us);
                                    if (itd != umi_str_del1_idx.end()) cand_mids.insert(cand_mids.end(), itd->second.begin(), itd->second.end());
                                    if (L > 1) {
                                        std::string del_s;
                                        del_s.reserve(L - 1);
                                        for (size_t i = 0; i < L; ++i) {
                                            del_s.assign(us, 0, i);
                                            del_s.append(us, i + 1, L - i - 1);
                                            auto it = umi_str_idx.find(del_s);
                                            if (it != umi_str_idx.end()) cand_mids.insert(cand_mids.end(), it->second.begin(), it->second.end());
                                            uint64_t d_pk = 0;
                                            if (del_s.size() <= 28 && pack_dna_inline(del_s, d_pk)) {
                                                auto it64 = umi_u64_idx.find(d_pk);
                                                if (it64 != umi_u64_idx.end()) cand_mids.insert(cand_mids.end(), it64->second.begin(), it64->second.end());
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        int best_m = -1;
                        uint32_t best_cnt = 0;
                        uint32_t req_parent = std::max<uint32_t>(2, 2 * pm.orig_cnt - 1);
                        if (!cand_mids.empty()) {
                            std::sort(cand_mids.begin(), cand_mids.end());
                            cand_mids.erase(std::unique(cand_mids.begin(), cand_mids.end()), cand_mids.end());
                            for (uint32_t mid : cand_mids) {
                                const auto& mc = mols[mid];
                                if (mc.orig_cnt < req_parent) continue;
                                bool share_g = false;
                                size_t ia = 0, ib = 0;
                                while (ia < pm.g_union.size() && ib < mc.g_union.size()) {
                                    if (pm.g_union[ia] == mc.g_union[ib]) { share_g = true; break; }
                                    if (pm.g_union[ia] < mc.g_union[ib]) ia++; else ib++;
                                }
                                if (!share_g) continue;
                                if (mc.orig_cnt > best_cnt || (mc.orig_cnt == best_cnt && best_m >= 0 && umi_cmp(mc.rep_umi, mols[best_m].rep_umi) < 0)) {
                                    best_cnt = mc.orig_cnt; best_m = static_cast<int>(mid);
                                }
                            }
                        }

                        if (best_m >= 0) {
                            auto& dst = mols[best_m];
                            dst.rec_ids.insert(dst.rec_ids.end(), pm.rec_ids.begin(), pm.rec_ids.end());
                            dst.g_union.insert(dst.g_union.end(), pm.g_union.begin(), pm.g_union.end());
                            std::sort(dst.g_union.begin(), dst.g_union.end());
                            dst.g_union.erase(std::unique(dst.g_union.begin(), dst.g_union.end()), dst.g_union.end());
                        } else {
                            uint32_t mid = static_cast<uint32_t>(mols.size());
                            uint64_t upk = pm.umi_pk;
                            mols.push_back({upk, pm.orig_cnt, std::move(pm.g_union), std::move(pm.rec_ids)});
                            if ((upk >> 63) == 0) {
                                size_t L = static_cast<size_t>((upk >> 58) & 31ULL);
                                if (L > 0) {
                                    umi_u64_idx[upk].push_back(mid);
                                    if (has_varlen_umi && L > 1) {
                                        for (size_t i = 0; i < L; ++i) umi_del1_idx[del1_u64(upk, i, L)].push_back(mid);
                                    }
                                }
                            } else {
                                const std::string& us = acc.umi_fallback_pool[static_cast<size_t>(upk & 0x7FFFFFFFFFFFFFFFULL)];
                                size_t L = us.size();
                                if (L > 0) {
                                    umi_str_idx[us].push_back(mid);
                                    if (has_varlen_umi && L > 1) {
                                        std::string del_s;
                                        del_s.reserve(L - 1);
                                        for (size_t i = 0; i < L; ++i) {
                                            del_s.assign(us, 0, i);
                                            del_s.append(us, i + 1, L - i - 1);
                                            umi_str_del1_idx[del_s].push_back(mid);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    std::unordered_map<uint32_t, uint32_t> single_g_mol_cnt;
                    if (apply_renyi2 && m_eff > 100.0) {
                        for (const auto& m : mols) {
                            if (m.g_union.size() == 1) single_g_mol_cnt[m.g_union[0]]++;
                        }
                        auto& ts = tls_ustats[static_cast<size_t>(omp_get_thread_num())];
                        for (const auto& m : mols) {
                            if ((m.rep_umi >> 63) == 0) {
                                size_t lu = static_cast<size_t>((m.rep_umi >> 58) & 31ULL);
                                if (lu == umi_mode_len) {
                                    for (size_t j = 0; j < lu && j < 20; ++j) {
                                        uint64_t b = (m.rep_umi >> (2ULL * j)) & 3ULL;
                                        ts.pos_cnt[j][b]++;
                                        ts.pos_tot[j]++;
                                    }
                                }
                            }
                            size_t cb = std::min<size_t>(CAV_MAX_C, std::max<size_t>(1, m.orig_cnt));
                            ts.pcr_all[cb]++;
                            if (m.g_union.size() == 1) {
                                auto it = single_g_mol_cnt.find(m.g_union[0]);
                                if (it != single_g_mol_cnt.end() && double(it->second) < unsat_cut) {
                                    ts.pcr_unsat[cb]++;
                                }
                            }
                        }
                    }

                    for (const auto& m : mols) {
                        std::vector<uint32_t> g_inter;
                        bool first_g = true;
                        for (size_t ri : m.rec_ids) {
                            const auto& gv = acc.gene_eq_pool[b_recs[ri].g_eq_id];
                            if (first_g) { g_inter = gv; first_g = false; }
                            else if (!g_inter.empty()) {
                                std::vector<uint32_t> tmp;
                                std::set_intersection(g_inter.begin(), g_inter.end(), gv.begin(), gv.end(), std::back_inserter(tmp));
                                g_inter.swap(tmp);
                            }
                        }
                        std::vector<uint32_t> g_final = g_inter.empty() ? m.g_union : std::move(g_inter);
                        MolEqKey mk;
                        if (g_final.size() == 1) {
                            uint32_t g0 = g_final[0];
                            uint8_t comb_mask = 0;
                            for (size_t ri : m.rec_ids) {
                                const auto& rec = b_recs[ri];
                                const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                                const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                                if (gv.size() == 1 || meta.masks.empty()) {
                                    comb_mask |= static_cast<uint8_t>(1u << std::min<uint32_t>(2, rec.status));
                                } else {
                                    auto it = std::lower_bound(gv.begin(), gv.end(), g0);
                                    if (it != gv.end() && *it == g0) comb_mask |= meta.masks[size_t(it - gv.begin())];
                                }
                            }
                            mk.genes = std::move(g_final);
                            mk.layers = {comb_mask ? mask_to_layer(comb_mask) : uint8_t(2)};
                        } else if (m.rec_ids.size() == 1) {
                            const auto& rec = b_recs[m.rec_ids[0]];
                            const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                            mk.genes = std::move(g_final);
                            if (meta.masks.size() == mk.genes.size()) {
                                mk.layers.resize(mk.genes.size());
                                for (size_t j = 0; j < mk.genes.size(); ++j) mk.layers[j] = mask_to_layer(meta.masks[j]);
                            } else {
                                mk.layers.assign(mk.genes.size(), static_cast<uint8_t>(std::min<uint32_t>(2, rec.status)));
                            }
                            if (meta.weights.size() == mk.genes.size()) mk.weights = meta.weights;
                        } else {
                            const size_t ng = g_final.size();
                            std::vector<uint8_t> cmask(ng, 0);
                            std::vector<double> logw(ng, 0.0);
                            bool any_w = false;
                            for (size_t ri : m.rec_ids) {
                                const auto& rec = b_recs[ri];
                                const auto& gv = acc.gene_eq_pool[rec.g_eq_id];
                                const auto& meta = acc.gene_eq_meta[rec.g_eq_id];
                                size_t ig = 0;
                                for (size_t j = 0; j < ng; ++j) {
                                    while (ig < gv.size() && gv[ig] < g_final[j]) ++ig;
                                    if (ig < gv.size() && gv[ig] == g_final[j]) {
                                        cmask[j] |= (meta.masks.size() == gv.size()) ? meta.masks[ig] : static_cast<uint8_t>(1u << std::min<uint32_t>(2, rec.status));
                                        if (meta.weights.size() == gv.size() && meta.weights[ig] < 255) {
                                            logw[j] += std::log2(double(meta.weights[ig]) / 255.0);
                                            any_w = true;
                                        }
                                    }
                                }
                            }
                            mk.genes = std::move(g_final);
                            mk.layers.resize(ng);
                            for (size_t j = 0; j < ng; ++j) mk.layers[j] = cmask[j] ? mask_to_layer(cmask[j]) : uint8_t(2);
                            if (any_w) {
                                double mlw = *std::max_element(logw.begin(), logw.end());
                                mk.weights.resize(ng);
                                bool all_255 = true;
                                for (size_t j = 0; j < ng; ++j) {
                                    int q = static_cast<int>(std::llround(255.0 * std::exp2(std::clamp(logw[j] - mlw, -30.0, 0.0))));
                                    mk.weights[j] = static_cast<uint8_t>(std::clamp(q, 1, 255));
                                    if (mk.weights[j] != 255) all_255 = false;
                                }
                                if (all_255) mk.weights.clear();
                            }
                        }
                        eq_tot[std::move(mk)] += 1.0;

                        if (compute_isoforms) {
                            std::vector<uint32_t> t_inter, t_union;
                            bool first_t = true;
                            for (size_t ri : m.rec_ids) {
                                uint32_t tid = b_recs[ri].t_eq_id;
                                if (tid == UINT32_MAX) continue;
                                const auto& tv = acc.tx_eq_pool[tid];
                                t_union.insert(t_union.end(), tv.begin(), tv.end());
                                if (first_t) { t_inter = tv; first_t = false; }
                                else if (!t_inter.empty()) {
                                    std::vector<uint32_t> tmp;
                                    std::set_intersection(t_inter.begin(), t_inter.end(), tv.begin(), tv.end(), std::back_inserter(tmp));
                                    t_inter.swap(tmp);
                                }
                            }
                            if (!t_inter.empty()) eq_tx[t_inter] += 1.0;
                            else if (!t_union.empty()) {
                                std::sort(t_union.begin(), t_union.end());
                                t_union.erase(std::unique(t_union.begin(), t_union.end()), t_union.end());
                                eq_tx[t_union] += 1.0;
                            }
                        }
                    }
                }

                std::vector<EqItem> g_items;
                g_items.reserve(eq_tot.size());
                for (const auto& [mk, c] : eq_tot) {
                    std::vector<float> fw;
                    if (!mk.weights.empty()) {
                        fw.resize(mk.weights.size());
                        for (size_t j = 0; j < mk.weights.size(); ++j) fw[j] = float(mk.weights[j]) / 255.0f;
                    }
                    g_items.push_back({mk.genes, c, std::move(fw)});
                }
                std::sort(g_items.begin(), g_items.end(), [](const EqItem& a, const EqItem& b) {
                    if (a.genes != b.genes) return a.genes < b.genes;
                    return a.weights < b.weights;
                });
                // Merge identical (genes, weights) differing only by splice layer before EM
                std::vector<EqItem> g_em_items;
                g_em_items.reserve(g_items.size());
                for (auto& it : g_items) {
                    if (!g_em_items.empty() && g_em_items.back().genes == it.genes && g_em_items.back().weights == it.weights) {
                        g_em_items.back().count += it.count;
                    } else {
                        g_em_items.push_back(std::move(it));
                    }
                }

                std::vector<std::pair<uint32_t, double>> g_tot, t_tot;
                std::unordered_map<uint32_t, double> theta_g, theta_t;
                solve_cell_em_squarem(g_em_items, g_tot, theta_g, 1e-3, 200);
                if (compute_isoforms && !eq_tx.empty()) {
                    std::vector<EqItem> tx_items; tx_items.reserve(eq_tx.size());
                    for (const auto& [gv, c] : eq_tx) tx_items.push_back({gv, c, {}});
                    std::sort(tx_items.begin(), tx_items.end(), [](const EqItem& a, const EqItem& b) { return a.genes < b.genes; });
                    solve_cell_em_squarem(tx_items, t_tot, theta_t);
                }

                // Single-pass per-gene splice-typed projection: exact algebraic S + U + A == X,
                // sorted deterministically by key so floating-point summation is 100% order-invariant!
                std::vector<const std::pair<const MolEqKey, double>*> eq_sorted;
                eq_sorted.reserve(eq_tot.size());
                for (const auto& kv : eq_tot) eq_sorted.push_back(&kv);
                std::sort(eq_sorted.begin(), eq_sorted.end(), [](const auto* a, const auto* b) {
                    if (a->first.genes != b->first.genes) return a->first.genes < b->first.genes;
                    if (a->first.weights != b->first.weights) return a->first.weights < b->first.weights;
                    return a->first.layers < b->first.layers;
                });
                std::unordered_map<uint32_t, double> g_spl, g_uns, g_amb, g_tot_map;
                for (const auto* kvp : eq_sorted) {
                    const auto& mk = kvp->first;
                    const double c = kvp->second;
                    if (mk.genes.size() == 1) {
                        uint32_t g = mk.genes[0];
                        g_tot_map[g] += c;
                        uint8_t ly = mk.layers.empty() ? 2 : mk.layers[0];
                        if (ly == 0) g_spl[g] += c; else if (ly == 1) g_uns[g] += c; else g_amb[g] += c;
                        continue;
                    }
                    double s = 0.0;
                    const bool has_w = (mk.weights.size() == mk.genes.size());
                    for (size_t j = 0; j < mk.genes.size(); ++j) {
                        auto it = theta_g.find(mk.genes[j]);
                        double th = (it != theta_g.end()) ? it->second : 0.0;
                        double w = has_w ? (double(mk.weights[j]) / 255.0) : 1.0;
                        s += w * th;
                    }
                    if (s > 1e-300) {
                        double inv = c / s;
                        for (size_t j = 0; j < mk.genes.size(); ++j) {
                            auto it = theta_g.find(mk.genes[j]);
                            double th = (it != theta_g.end()) ? it->second : 0.0;
                            double w = has_w ? (double(mk.weights[j]) / 255.0) : 1.0;
                            double v = w * th * inv;
                            if (v > 0.0) {
                                uint32_t g = mk.genes[j];
                                g_tot_map[g] += v;
                                uint8_t ly = mk.layers[j];
                                if (ly == 0) g_spl[g] += v; else if (ly == 1) g_uns[g] += v; else g_amb[g] += v;
                            }
                        }
                    } else {
                        double ws = 0.0;
                        if (has_w) for (uint8_t w : mk.weights) ws += double(w) / 255.0;
                        for (size_t j = 0; j < mk.genes.size(); ++j) {
                            double w = (has_w && ws > 1e-300) ? ((double(mk.weights[j]) / 255.0) / ws) : (1.0 / double(mk.genes.size()));
                            double v = c * w;
                            uint32_t g = mk.genes[j];
                            g_tot_map[g] += v;
                            uint8_t ly = mk.layers[j];
                            if (ly == 0) g_spl[g] += v; else if (ly == 1) g_uns[g] += v; else g_amb[g] += v;
                        }
                    }
                }
                g_tot.clear(); g_tot.reserve(g_tot_map.size());
                for (const auto& [g, v] : g_tot_map) if (v > 1e-12) g_tot.push_back({g, v});

                // Saturation correction is applied smoothly post-shard via top-down acyclic cavity inversion.

                std::sort(g_tot.begin(), g_tot.end());
                double tot_u = 0.0, spl_u = 0.0, uns_u = 0.0;
                co.tot.reserve(g_tot.size());
                for (const auto& [g, v] : g_tot) { tot_u += v; co.tot.push_back({g, static_cast<float>(v)}); }
                for (const auto& [g, v] : g_spl) spl_u += v;
                for (const auto& [g, v] : g_uns) uns_u += v;
                auto sort_map = [](const std::unordered_map<uint32_t, double>& mp, std::vector<std::pair<uint32_t, float>>& dst) {
                    dst.reserve(mp.size());
                    for (const auto& [g, v] : mp) if (v > 1e-9) dst.push_back({g, static_cast<float>(v)});
                    std::sort(dst.begin(), dst.end());
                };
                sort_map(g_spl, co.spl);
                sort_map(g_uns, co.uns);
                sort_map(g_amb, co.amb);
                if (compute_isoforms) {
                    std::sort(t_tot.begin(), t_tot.end());
                    co.iso.reserve(t_tot.size());
                    for (const auto& [t, v] : t_tot) co.iso.push_back({t, static_cast<float>(v)});
                }
                co.tot_umis = static_cast<float>(tot_u);
                co.spl_frac = static_cast<float>(spl_u / std::max(1.0, tot_u));
                co.uns_frac = static_cast<float>(uns_u / std::max(1.0, tot_u));
            }

            // Append this shard's cells directly to final CSRs and immediately free shard memory!
            for (size_t ci = 0; ci < n_sh_cells; ++ci) {
                auto& co = sh_outs[ci];
                qr.obs_names.push_back(std::move(co.name));
                qr.obs_reads.push_back(co.n_reads);
                qr.obs_umis.push_back(co.tot_umis);
                qr.obs_genes.push_back(static_cast<int64_t>(co.tot.size()));
                qr.obs_pep.push_back(co.mean_pep);
                for (auto& [g, v] : co.tot) { qr.X_tot.indices.push_back(int32_t(g)); qr.X_tot.data.push_back(v); }
                qr.X_tot.indptr.push_back(int64_t(qr.X_tot.indices.size()));
                for (auto& [g, v] : co.spl) { qr.X_spl.indices.push_back(int32_t(g)); qr.X_spl.data.push_back(v); }
                qr.X_spl.indptr.push_back(int64_t(qr.X_spl.indices.size()));
                for (auto& [g, v] : co.uns) { qr.X_uns.indices.push_back(int32_t(g)); qr.X_uns.data.push_back(v); }
                qr.X_uns.indptr.push_back(int64_t(qr.X_uns.indices.size()));
                for (auto& [g, v] : co.amb) { qr.X_amb.indices.push_back(int32_t(g)); qr.X_amb.data.push_back(v); }
                qr.X_amb.indptr.push_back(int64_t(qr.X_amb.indices.size()));
                if (compute_isoforms) {
                    for (auto& [t, v] : co.iso) { qr.X_iso.indices.push_back(int32_t(t)); qr.X_iso.data.push_back(v); }
                    qr.X_iso.indptr.push_back(int64_t(qr.X_iso.indices.size()));
                }
            }
            b_recs.clear();
        }
    } catch (...) {
        cleanup_corr();
        throw;
    }
    cleanup_corr();

    const size_t n_cells = qr.obs_names.size();
    qr.X_tot.n_rows = qr.X_spl.n_rows = qr.X_uns.n_rows = qr.X_amb.n_rows = static_cast<uint32_t>(n_cells);
    if (compute_isoforms) qr.X_iso.n_rows = static_cast<uint32_t>(n_cells);

    // 4b. Top-down acyclic cavity inversion for directional edit-1 UMI saturation
    //     using per-position deduplicated M_eff and empirical single-molecule PCR PMF.
    if (apply_renyi2 && has_umi && n_cells > 0) {
        ThreadUmiStats gstat;
        for (const auto& ts : tls_ustats) {
            for (size_t j = 0; j < 20; ++j) {
                gstat.pos_tot[j] += ts.pos_tot[j];
                for (int b = 0; b < 4; ++b) gstat.pos_cnt[j][b] += ts.pos_cnt[j][b];
            }
            for (size_t c = 0; c <= CAV_MAX_C; ++c) {
                gstat.pcr_unsat[c] += ts.pcr_unsat[c];
                gstat.pcr_all[c] += ts.pcr_all[c];
            }
        }
        double eff_m = m_eff;
        double k_nb = 3.0 * double(std::max<size_t>(1, umi_mode_len));
        if (umi_mode_len >= 1 && gstat.pos_tot[0] >= 20) {
            double pm = 1.0, pknb = 0.0;
            bool ok_pos = true;
            for (size_t j = 0; j < umi_mode_len; ++j) {
                if (gstat.pos_tot[j] < 20) { ok_pos = false; break; }
                double inv_t = 1.0 / double(gstat.pos_tot[j]);
                double p2 = 0.0;
                for (int b = 0; b < 4; ++b) { double pb = double(gstat.pos_cnt[j][b]) * inv_t; p2 += pb * pb; }
                if (p2 <= 0.0) { ok_pos = false; break; }
                pm *= (1.0 / p2);
                pknb += (1.0 - p2) / p2;
            }
            if (ok_pos && std::isfinite(pm) && pm > 1.0) { eff_m = pm; k_nb = pknb; }
        }
        qr.umi_m_eff = eff_m;

        if (eff_m > 100.0) {
            double max_u = 0.0;
            for (float v : qr.X_tot.data) if (double(v) > max_u) max_u = double(v);
            if (max_u * k_nb / eff_m > 1e-6) {
                uint64_t n_unsat = 0;
                for (size_t c = 1; c <= CAV_MAX_C; ++c) n_unsat += gstat.pcr_unsat[c];
                const uint64_t* hist = (n_unsat >= 50) ? gstat.pcr_unsat : gstat.pcr_all;
                CavityInverter inv;
                inv.fit(eff_m, double(std::max<size_t>(1, umi_mode_len)), k_nb, hist, CAV_MAX_C);
                if (inv.valid) {
                    int64_t n_over = 0;
                    for (size_t ci = 0; ci < n_cells; ++ci) {
                        int64_t t0i = qr.X_tot.indptr[ci], t1i = qr.X_tot.indptr[ci + 1];
                        int64_t sp = qr.X_spl.indptr[ci], se = qr.X_spl.indptr[ci + 1];
                        int64_t up = qr.X_uns.indptr[ci], ue = qr.X_uns.indptr[ci + 1];
                        int64_t ap = qr.X_amb.indptr[ci], ae = qr.X_amb.indptr[ci + 1];
                        double row_sum = 0.0;
                        bool row_changed = false;
                        for (int64_t ti = t0i; ti < t1i; ++ti) {
                            double u = double(qr.X_tot.data[ti]);
                            bool ov = false;
                            double u_c = inv.invert(u, ov);
                            if (ov) n_over++;
                            double sc = (u > 1e-12) ? (u_c / u) : 1.0;
                            if (std::abs(sc - 1.0) > 1e-7) {
                                int32_t g = qr.X_tot.indices[ti];
                                float sf = 0.0f, uf = 0.0f, af = 0.0f;
                                while (sp < se && qr.X_spl.indices[sp] < g) ++sp;
                                if (sp < se && qr.X_spl.indices[sp] == g) { sf = static_cast<float>(double(qr.X_spl.data[sp]) * sc); qr.X_spl.data[sp] = sf; }
                                while (up < ue && qr.X_uns.indices[up] < g) ++up;
                                if (up < ue && qr.X_uns.indices[up] == g) { uf = static_cast<float>(double(qr.X_uns.data[up]) * sc); qr.X_uns.data[up] = uf; }
                                while (ap < ae && qr.X_amb.indices[ap] < g) ++ap;
                                if (ap < ae && qr.X_amb.indices[ap] == g) { af = static_cast<float>(double(qr.X_amb.data[ap]) * sc); qr.X_amb.data[ap] = af; }
                                float sum_f = sf + uf + af;
                                qr.X_tot.data[ti] = (sum_f > 0.0f) ? sum_f : static_cast<float>(u_c);
                                row_changed = true;
                            }
                            row_sum += double(qr.X_tot.data[ti]);
                        }
                        if (row_changed) qr.obs_umis[ci] = static_cast<float>(row_sum);
                    }
                    qr.n_oversaturated_entries = n_over;
                }
            }
        }
    }

    // 5. Output row order is deterministic (content-hashed shard order, sorted lexicographically within each shard).

    // 6. Strictly Scale-Invariant Zipf-Critical Log-Rank Inflection Cell Caller:
    //    On y(t) = log10(max(1, u(10^t))) vs t = log10(rank), -dy/dt = 1.0 is the Zipf integrability boundary
    //    where local molecule flux r * u(r) transitions from rising (cell/ambient plateau) to falling.
    //    Every cliff with -dy/dt > 1.0 is scored by a single dimensionless, strictly scale-invariant functional:
    //      score = slope * ((y_mid - y_min) / (y_max - y_min))^2
    //    which smoothly prioritizes the upper cell-to-ambient cliff over a terminal ambient-to-dust cliff with
    //    zero absolute UMI cutoffs and zero multi-tier fallback ladders.
    qr.obs_p_cell.assign(n_cells, 1.0f);
    qr.obs_is_cell.assign(n_cells, 1);
    qr.n_cells_called = static_cast<int64_t>(n_cells);
    if (n_cells >= 20) {
        std::vector<double> u_desc(n_cells);
        for (size_t i = 0; i < n_cells; ++i) u_desc[i] = std::max(1.0, double(qr.obs_umis[i]));
        std::sort(u_desc.begin(), u_desc.end(), std::greater<double>());
        const size_t r_min = std::min<size_t>(10, n_cells - 1);
        const double t_lo = std::log10(double(r_min));
        const double t_hi = std::log10(double(n_cells));
        if (t_hi > t_lo + 0.05) {
            constexpr int G = 200;
            double tg[G], yg[G], ysm[G], sl[G];
            for (int i = 0; i < G; ++i) {
                tg[i] = t_lo + (t_hi - t_lo) * double(i) / double(G - 1);
                size_t ridx = std::min<size_t>(n_cells - 1, static_cast<size_t>(std::max(0.0, std::round(std::pow(10.0, tg[i])) - 1.0)));
                yg[i] = std::log10(u_desc[ridx]);
            }
            constexpr int R = 12;
            double kern[2 * R + 1], ksum = 0.0;
            for (int k = -R; k <= R; ++k) { kern[k + R] = std::exp(-0.5 * (double(k) / 4.0) * (double(k) / 4.0)); ksum += kern[k + R]; }
            for (int k = 0; k <= 2 * R; ++k) kern[k] /= ksum;
            for (int i = 0; i < G; ++i) {
                double acc_y = 0.0;
                for (int k = -R; k <= R; ++k) {
                    int j = std::clamp(i + k, 0, G - 1);
                    acc_y += yg[j] * kern[k + R];
                }
                ysm[i] = acc_y;
            }
            const double dt = (t_hi - t_lo) / double(G - 1);
            for (int i = 0; i < G; ++i) {
                int i0 = std::max(0, i - 1), i1 = std::min(G - 1, i + 1);
                sl[i] = -(ysm[i1] - ysm[i0]) / (double(i1 - i0) * dt);
            }
            const double y_max = ysm[0], y_min = ysm[G - 1];
            const double y_span = std::max(0.1, y_max - y_min);
            double best_sc = -1.0, best_y = 0.0, best_w = 0.1;
            for (int i = 2; i < G - 2; ++i) {
                if (sl[i] > sl[i - 1] && sl[i] >= sl[i + 1] && sl[i] > 1.0) {
                    int jl = i, jr = i;
                    while (jl > 0 && sl[jl] > 0.5) jl--;
                    while (jr < G - 1 && sl[jr] > 0.5) jr++;
                    double rel_mid = std::clamp((ysm[i] - y_min) / y_span, 0.0, 1.0);
                    double sc = sl[i] * rel_mid * rel_mid;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_y = ysm[i];
                        best_w = std::max(0.05, 0.25 * std::max(0.05, ysm[jl] - ysm[jr]));
                    }
                }
            }
            if (best_sc > 0.0) {
                int64_t nc = 0;
                for (size_t i = 0; i < n_cells; ++i) {
                    double xi = std::log10(std::max(1.0, double(qr.obs_umis[i])));
                    double p = 1.0 / (1.0 + std::exp(std::clamp((best_y - xi) / best_w, -50.0, 50.0)));
                    qr.obs_p_cell[i] = static_cast<float>(p);
                    qr.obs_is_cell[i] = (p >= 0.5) ? 1 : 0;
                    nc += qr.obs_is_cell[i];
                }
                qr.n_cells_called = nc;
                refine_p_cell_ambient_bhatt(qr, n_genes, nt);
            }
        }
    }

    qr.quant_sec = omp_get_wtime() - t0;
    return qr;
}

} // namespace vernier

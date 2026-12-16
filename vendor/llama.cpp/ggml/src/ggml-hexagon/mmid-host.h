// Host side of the NPU MUL_MAT_ID offload for IQ experts (ggml-hexagon.cpp), kept free of the Hexagon SDK so a
// PC test can run the same code (llama.rn tests/npu_offload_probe.cpp): which ops are taken, the expert ids, and
// the gather tiles (htp/hmx-iq-kernels.h) the experts are packed into.
//
// The includer provides ggml-common.h with its tables (GGML_COMMON_IMPL_CPP) and ggml-impl.h.
#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <vector>

// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS: gather tiles for the HMX matmul_id path only, driven by ggml-cpu's MUL_MAT_ID
// offload. supports_op never offers them: the tiles cannot be turned back into ggml blocks, so they must never be
// a weight another backend falls back on.
static inline bool ggml_hexagon_is_iq_type(enum ggml_type type) {
    return type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS;
}

// Bytes of one 32x32 tile (HTP_MM_WEIGHT_TILE_SIZE_IQ2 / _IQ3 in htp/matmul-ops.h).
static inline size_t hex_iq_tile_size(enum ggml_type type) {
    return type == GGML_TYPE_IQ3_XXS ? 768 : 512;
}

// Why ggml-cpu's MUL_MAT_ID `dst` cannot go to the NPU, or NULL when it can (shape-wise; the HMX plan is checked
// separately). The expert ids arrive as a view of the top-k sort (n_used of each n_expert row), so their rows
// may be strided.
static inline const char * hex_mmid_reject_reason(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1], * ids = dst->src[2];
    if (!ggml_hexagon_is_iq_type(src0->type)) {
        return "experts not in an IQ2/IQ3 type";
    }
    if (src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
        ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return "unexpected tensor types";
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return "non-contiguous weights or activations";
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[1] % 32 != 0 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return "matrix shape not in whole tiles";
    }
    return nullptr;
}

// The ids, row by row, into a contiguous [ids->ne[0], ids->ne[1]] buffer.
static inline void hex_mmid_copy_ids(const struct ggml_tensor * ids, int32_t * out) {
    for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
        memcpy(out + i1 * ids->ne[0], (const char *) ids->data + i1 * ids->nb[1], (size_t) ids->ne[0] * sizeof(int32_t));
    }
}

// Which of the n_as experts the contiguous ids name.
static inline void hex_mmid_used_experts(const int32_t * ids, int64_t n, int n_as, std::vector<uint8_t> & used) {
    used.assign((size_t) n_as, 0);
    for (int64_t i = 0; i < n; i++) {
        if (ids[i] >= 0 && ids[i] < n_as) used[(size_t) ids[i]] = 1;
    }
}

// One 32-row x 32-k tile: blk[r] is row r's super-block holding this tile's k range (NULL: a padding row), ib32
// the 32-weight group of the super-block. Layout: htp/hmx-iq-kernels.h.
static inline void repack_iq_tile(enum ggml_type type, uint8_t * tile, const uint8_t * const * blk, int ib32) {
    const uint32_t gb = type == GGML_TYPE_IQ3_XXS ? 512 : 256;
    uint16_t * go = (uint16_t *) tile;
    uint8_t  * sg = tile + gb;
    ggml_half * sa = (ggml_half *) (tile + gb + 128);
    ggml_half * sb = sa + 32;
    for (int r = 0; r < 32; r++) {
        const uint8_t * b = blk[r];
        if (!b) {
            for (uint32_t g = 0; g < gb / 64; g++) go[g*32 + r] = 0;
            for (int g = 0; g < 4; g++) sg[g*32 + r] = 0;
            sa[r] = sb[r] = GGML_FP32_TO_FP16(0.0f);
            continue;
        }
        ggml_half dh; memcpy(&dh, b, sizeof(dh));
        const float d = GGML_FP16_TO_FP32(dh);
        if (type == GGML_TYPE_IQ2_XXS) {
            uint32_t a0, a1;
            memcpy(&a0, b + 2 + 8*ib32, 4); memcpy(&a1, b + 2 + 8*ib32 + 4, 4);
            for (int l = 0; l < 4; l++) {
                go[l*32 + r] = (uint16_t) (((a0 >> 8*l) & 255) * 8);
                sg[l*32 + r] = ksigns_iq2xs[(a1 >> 7*l) & 127];
            }
            sa[r] = sb[r] = GGML_FP32_TO_FP16(d * (0.5f + (a1 >> 28)) * 0.25f);
        } else if (type == GGML_TYPE_IQ2_XS) {
            const uint8_t * qs = b + 2, * sc = b + 2 + 64;
            for (int l = 0; l < 4; l++) {
                uint16_t q; memcpy(&q, qs + 2*(4*ib32 + l), 2);
                go[l*32 + r] = (uint16_t) ((q & 511) * 8);
                sg[l*32 + r] = ksigns_iq2xs[q >> 9];
            }
            sa[r] = GGML_FP32_TO_FP16(d * (0.5f + (sc[ib32] & 0xf)) * 0.25f);
            sb[r] = GGML_FP32_TO_FP16(d * (0.5f + (sc[ib32] >> 4)) * 0.25f);
        } else if (type == GGML_TYPE_IQ2_S) {
            const uint8_t * qs = b + 2, * signs = qs + 32, * qh = b + 2 + 64, * sc = qh + 8;
            for (int l = 0; l < 4; l++) {
                go[l*32 + r] = (uint16_t) ((qs[4*ib32 + l] | ((qh[ib32] << (8 - 2*l)) & 0x300)) * 8);
                sg[l*32 + r] = signs[4*ib32 + l];
            }
            sa[r] = GGML_FP32_TO_FP16(d * (0.5f + (sc[ib32] & 0xf)) * 0.25f);
            sb[r] = GGML_FP32_TO_FP16(d * (0.5f + (sc[ib32] >> 4)) * 0.25f);
        } else { // IQ3_XXS
            const uint8_t * qs = b + 2 + 8*ib32, * ss = b + 2 + 64;
            uint32_t a; memcpy(&a, ss + 4*ib32, 4);
            for (int h = 0; h < 8; h++) go[h*32 + r] = (uint16_t) (qs[h] * 4);
            for (int l = 0; l < 4; l++) sg[l*32 + r] = ksigns_iq2xs[(a >> 7*l) & 127];
            sa[r] = sb[r] = GGML_FP32_TO_FP16(d * (0.5f + (a >> 28)) * 0.5f);
        }
    }
}

// The 32-row column tile ct of one matrix (n_rows x ne0 blocks at src) into its ne0/32 tiles at dst, in the
// order the HMX kernels read: tile (ct, kt) at (ct * n_k_tiles + kt) * tile_size.
static inline void repack_iq_col_tile(enum ggml_type type, uint8_t * dst, const uint8_t * src, int64_t ne0, int64_t n_rows, int ct) {
    const size_t row_size  = ggml_row_size(type, ne0);
    const size_t bsize     = ggml_type_size(type);
    const int    n_k_tiles = (int) (ne0 / 32);
    const size_t tile_size = hex_iq_tile_size(type);
    const uint8_t * blk[32];
    for (int kt = 0; kt < n_k_tiles; kt++) {
        const int sb = kt / 8;
        for (int r = 0; r < 32; r++) {
            const int64_t row = (int64_t) ct * 32 + r;
            blk[r] = row < n_rows ? src + row * row_size + sb * bsize : nullptr;
        }
        repack_iq_tile(type, dst + ((size_t) ct * n_k_tiles + kt) * tile_size, blk, kt % 8);
    }
}

// ** Writing on the NPU: a pool of packed experts that outlives the op (LLAMA_NPU_GEN_EXPERTS_MB).
//
// A written token uses 8 experts per layer; packing them for every op would cost the CPU more than computing
// them. The pool keeps packed experts in slots of one shared buffer per packed size (an IQ2 matrix packs to
// 512 KiB, IQ3 to 768 KiB), least recently used out first, so an op packs only the experts it misses and the
// NPU reads every expert of the op from the pool, by slot (the op's ids are rewritten to slots).
//
// Pure bookkeeping: no NPU, no memory of its own; the slots' bytes are the caller's.
#include <unordered_map>

struct hex_expert_pool {
    size_t   slot_size = 0;
    int      n_slots   = 0;
    uint64_t clock     = 0;
    std::vector<const void *> owner;    // per slot: the expert matrix tensor it holds an expert of, or NULL
    std::vector<int>          expert;   // per slot: which expert
    std::vector<uint64_t>     used;     // per slot: when last used (pool clock)
    std::vector<uint64_t>     op;       // per slot: the op it was last claimed for, never evicted within it
    std::unordered_map<const void *, std::vector<int>> where;  // tensor -> slot of each expert, -1 when not held
    uint64_t hits = 0, misses = 0;

    void init(size_t slot_bytes, int slots) {
        slot_size = slot_bytes;
        n_slots   = slots;
        owner.assign((size_t) slots, nullptr);
        expert.assign((size_t) slots, -1);
        used.assign((size_t) slots, 0);
        op.assign((size_t) slots, 0);
        where.clear();
    }

    // The slot for expert e of `tensor` (n_as experts) in op `op_id` (> 0, rising), and whether it must be packed
    // (a miss). -1 when every slot is taken by this op (the pool is smaller than one op).
    int claim(const void * tensor, int n_as, int e, uint64_t op_id, bool * miss) {
        auto & w = where[tensor];
        if (w.empty()) w.assign((size_t) n_as, -1);
        ++clock;
        int s = w[(size_t) e];
        if (s >= 0) {
            used[(size_t) s] = clock;
            op[(size_t) s]   = op_id;
            hits++;
            *miss = false;
            return s;
        }
        // least recently used slot not claimed by this op; an empty one first
        int best = -1;
        for (int i = 0; i < n_slots; i++) {
            if (op[(size_t) i] == op_id) continue;
            if (!owner[(size_t) i]) { best = i; break; }
            if (best < 0 || used[(size_t) i] < used[(size_t) best]) best = i;
        }
        if (best < 0) return -1;
        if (owner[(size_t) best]) where[owner[(size_t) best]][(size_t) expert[(size_t) best]] = -1;
        owner[(size_t) best]  = tensor;
        expert[(size_t) best] = e;
        used[(size_t) best]   = clock;
        op[(size_t) best]     = op_id;
        w[(size_t) e]         = best;
        misses++;
        *miss = true;
        return best;
    }

    // The slot holding expert e of `tensor`, or -1; looks only (claim marks it used).
    int find(const void * tensor, int e) const {
        auto it = where.find(tensor);
        if (it == where.end() || e < 0 || (size_t) e >= it->second.size()) return -1;
        return it->second[(size_t) e];
    }

    // Mark slot s used by op `op_id` (a hit found with find).
    void touch(int s, uint64_t op_id) {
        if (s < 0 || s >= n_slots) return;
        used[(size_t) s] = ++clock;
        op[(size_t) s]   = op_id;
        hits++;
    }

    // Undo a claim whose packing did not happen (the op went back to the CPU): the slot holds nothing usable.
    void drop(int s) {
        if (s < 0 || s >= n_slots || !owner[(size_t) s]) return;
        where[owner[(size_t) s]][(size_t) expert[(size_t) s]] = -1;
        owner[(size_t) s]  = nullptr;
        expert[(size_t) s] = -1;
        used[(size_t) s]   = 0;
    }
};

// Slots per packed size from a byte budget, in proportion to the bytes each size takes in one pass of the model
// (bytes_per_size: packed size -> sum of the packed sizes of every expert matrix of that size). At least
// min_slots of each, or none when the budget cannot give them that.
static inline std::vector<std::pair<size_t, int>> hex_pool_plan(const std::vector<std::pair<size_t, size_t>> & bytes_per_size,
                                                                 size_t budget, int min_slots) {
    std::vector<std::pair<size_t, int>> out;
    size_t total = 0;
    for (auto & b : bytes_per_size) total += b.second;
    if (total == 0) return out;
    for (auto & b : bytes_per_size) {
        const double share = (double) b.second / (double) total;
        const int slots = (int) ((double) budget * share / (double) b.first);
        if (slots < min_slots) return {};
        out.push_back({ b.first, slots });
    }
    return out;
}

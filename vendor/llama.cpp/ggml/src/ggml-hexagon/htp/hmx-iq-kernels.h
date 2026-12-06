// IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS weights for the HMX matmul_id path.
//
// The host repacks each 32-row x 32-k tile (one 32-weight group of a 256-weight super-block, for 32 rows) into an
// "IQ gather tile" (ggml-hexagon.cpp, repack_iq_tiled), so the DSP decodes it with gathers and no scalar code:
//   bytes   0..255  (IQ3_XXS: 0..511): uint16 byte offset into the grid table, [grid group][row]
//                   (8 weights per grid entry; IQ3_XXS: 4 weights, so 8 grid groups)
//   then 128 bytes: uint8 sign byte (bit j set: weight j of the 8 is negative), [sign group][row]
//   then 64 bytes:  fp16 scale per row for k 0..15, then 64 bytes for k 16..31
// The output is the HMX fp16 weight tile: element (row r, k) at (k/2)*64 + r*2 + (k&1). The grid table and one
// 8-vector gather buffer per thread live in VTCM (htp_context.iq_*), set up by the matmul before decoding.
// Checked against ggml-quants.c on blocks of a real model in the Hexagon simulator (v75): within fp16 rounding
// (max relative error 1.5e-3), about 0.45 cycles a weight.
#pragma once

#include "iq-grids.h"

static inline HVX_Vector hmx_iq_dup_group(HVX_Vector v, int odd) {
    // v holds two groups of 32 halfwords; [g | g] of the low (odd = 0) or the high group
    const HVX_VectorPred first = Q6_Q_vsetq_R(64);
    HVX_Vector rot = Q6_V_vror_VR(v, 64);
    return odd ? Q6_V_vmux_QVV(first, rot, v) : Q6_V_vmux_QVV(first, v, rot);
}

static void hmx_iq_decode_tile(int iq3, const uint8_t * tile, __fp16 * dst,
                               const uint8_t * grid_vtcm, uint32_t grid_len, HVX_Vector * gather_buf) {
    const uint32_t gb = iq3 ? 512 : 256;
    const HVX_VectorPred first = Q6_Q_vsetq_R(64);
    // sign bytes [g][r] -> halfwords with the byte in both halves (x * 0x0101)
    HVX_VectorPair sp = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *) (tile + gb));
    HVX_Vector s01 = Q6_V_vor_VV(Q6_V_lo_W(sp), Q6_Vh_vasl_VhR(Q6_V_lo_W(sp), 8));
    HVX_Vector s23 = Q6_V_vor_VV(Q6_V_hi_W(sp), Q6_Vh_vasl_VhR(Q6_V_hi_W(sp), 8));
    const HVX_Vector zero = Q6_V_vzero(), ones = Q6_V_vsplat_R(-1);
    // scales: [a0,a0,a1,a1,...] for k 0..15 and the same for k 16..31
    HVX_VectorPair scp = Q6_W_vshuff_VVR(*(const HVX_Vector *) (tile + gb + 128), *(const HVX_Vector *) (tile + gb + 128), -2);
    HVX_Vector sc_a = Q6_V_lo_W(scp), sc_b = Q6_V_hi_W(scp);
    // the tile's 8 gathers first, then read them: their latencies overlap
    for (int q = 0; q < 8; q++) {          // pairs 2q, 2q+1
        const int p = 2*q;
        HVX_Vector go, sub;
        if (!iq3) {
            const int g = p / 4;           // 8-weight grid group
            go  = hmx_iq_dup_group(((const HVX_Vector *) tile)[g / 2], g & 1);
            sub = Q6_V_vmux_QVV(first, Q6_Vh_vsplat_R((p % 4) * 2), Q6_Vh_vsplat_R((p % 4 + 1) * 2));
        } else {
            const int h = p / 2;           // 4-weight grid group: pairs 2h, 2h+1
            go  = hmx_iq_dup_group(((const HVX_Vector *) tile)[h / 2], h & 1);
            sub = Q6_V_vmux_QVV(first, Q6_Vh_vsplat_R(0), Q6_Vh_vsplat_R(2));
        }
        Q6_vgather_ARMVh(&gather_buf[q], (uint32_t) grid_vtcm, grid_len - 1, Q6_Vh_vadd_VhVh(go, sub));
    }
    for (int q = 0; q < 8; q++) {
        const int p = 2*q;
        const int g = p / 4;               // sign group
        HVX_Vector so = hmx_iq_dup_group(g < 2 ? s01 : s23, g & 1);
        // bit of each output byte: (pair % 4) * 2 + k parity
        const int b0 = (p % 4) * 2, b1 = (p % 4 + 1) * 2;
        HVX_Vector bits = Q6_V_vmux_QVV(first, Q6_Vh_vsplat_R((1 << b0) | (2 << b0 << 8)), Q6_Vh_vsplat_R((1 << b1) | (2 << b1 << 8)));
        HVX_Vector sv = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(so, bits), zero), zero, ones);
        HVX_Vector gv = gather_buf[q];
        // signed bytes: grid value, negated where the mask is 0xFF: (g ^ m) - m
        HVX_Vector v = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(gv, sv), sv);
        HVX_VectorPair w = Q6_Wh_vunpack_Vb(v);
        HVX_Vector scale = p < 8 ? sc_a : sc_b;
        ((HVX_Vector *) dst)[p]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w)), scale));
        ((HVX_Vector *) dst)[p + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w)), scale));
    }
}

// the grid table of an IQ type, NULL for others
static inline const uint8_t * hmx_iq_grid(int weight_type, uint32_t * len) {
    switch (weight_type) {
        case HTP_TYPE_IQ2_XXS: *len = sizeof(htp_iq2xxs_grid); return (const uint8_t *) htp_iq2xxs_grid;
        case HTP_TYPE_IQ2_XS:  *len = sizeof(htp_iq2xs_grid);  return (const uint8_t *) htp_iq2xs_grid;
        case HTP_TYPE_IQ2_S:   *len = sizeof(htp_iq2s_grid);   return (const uint8_t *) htp_iq2s_grid;
        case HTP_TYPE_IQ3_XXS: *len = sizeof(htp_iq3xxs_grid); return (const uint8_t *) htp_iq3xxs_grid;
        default:               *len = 0;                       return NULL;
    }
}

// thread i decodes its tiles with its own gather buffer
static void dequantize_tiled_worker_loop_iq(unsigned int n, unsigned int i, void * data) {
    tiled_dequantize_state_t * state = (tiled_dequantize_state_t *) data;
    struct htp_thread_trace * tr = &state->traces[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    const struct htp_context * ctx = state->ctx;
    const int iq3 = state->weight_type == HTP_TYPE_IQ3_XXS;
    HVX_Vector * gbuf = (HVX_Vector *) ctx->iq_gather + 8 * i;
    for (unsigned int task_id = i; task_id < (unsigned int) state->n_tasks; task_id += n) {
        const int start = task_id * state->n_tiles_per_task;
        const int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        for (int t = start; t < end; t++) {
            hmx_iq_decode_tile(iq3, state->src + t * state->aligned_tile_size, state->dst + t * HTP_MM_HMX_TILE_N_ELMS,
                               ctx->iq_grid, ctx->iq_grid_len, gbuf);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

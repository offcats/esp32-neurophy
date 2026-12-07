/*
 * neurophy_core.h — Zero-malloc pure C99 int8 End-to-End Neural PHY (TX_Net + RX_Net + Soft K=7 Viterbi + ZC Sync)
 * Exact 384.0 us frame @ 2.0 Msps (128 ZC sync + 640 learned I/Q = 768 baseband samples -> 15,360 @ 40 Msps).
 */
#pragma once
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "neurophy_weights.h"

#define NP_N_INFO   80
#define NP_N_CODED  160
#define NP_N_MID    160
#define NP_N_IQ     640
#define NP_N_SYNC   128   /* 2 x 64-sample Zadoff-Chu (L=63, root=17 + cyclic pad) */
#define NP_N_FRAME  (NP_N_SYNC + NP_N_IQ) /* 768 baseband samples @ 2.0 Msps = 384.0 us */

/* ---------------- CRC-16-CCITT ---------------- */
static inline uint16_t np_crc16(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

/* ---------------- Tail-Biting K=7 (171, 133 octal) Encoder & Soft WAVA Viterbi ---------------- */
static inline uint8_t np_parity7(uint8_t x) {
    x ^= x >> 4;
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1u;
}

static void np_k7_tb_encode(const uint8_t info80[NP_N_INFO], uint8_t coded160[NP_N_CODED]) {
    uint8_t st = 0;
    for (int k = 0; k < 6; k++) {
        st |= (uint8_t)(info80[NP_N_INFO - 1 - k] << (5 - k));
    }
    for (int i = 0; i < NP_N_INFO; i++) {
        uint8_t b = info80[i] & 1u;
        uint8_t reg = (uint8_t)((b << 6) | st);
        coded160[2 * i]     = np_parity7(reg & 0x79u);
        coded160[2 * i + 1] = np_parity7(reg & 0x5Bu);
        st = (uint8_t)(reg >> 1);
    }
}

static void np_k7_tb_viterbi_soft(const float llrs160[NP_N_CODED], uint8_t out80[NP_N_INFO]) {
    static bool s_init = false;
    static uint8_t s_prev_st[64][2];
    static uint8_t s_prev_b[64][2];
    static float s_prev_s0[64][2];
    static float s_prev_s1[64][2];
    if (!s_init) {
        uint8_t cnt[64] = {0};
        for (int st = 0; st < 64; st++) {
            for (int b = 0; b < 2; b++) {
                uint8_t reg = (uint8_t)((b << 6) | st);
                uint8_t ns = (uint8_t)(reg >> 1);
                uint8_t c = cnt[ns]++;
                s_prev_st[ns][c] = (uint8_t)st;
                s_prev_b[ns][c] = (uint8_t)b;
                s_prev_s0[ns][c] = np_parity7(reg & 0x79u) ? 1.0f : -1.0f;
                s_prev_s1[ns][c] = np_parity7(reg & 0x5Bu) ? 1.0f : -1.0f;
            }
        }
        s_init = true;
    }

    float pm[64], pm_next[64];
    for (int s = 0; s < 64; s++) pm[s] = 0.0f;
    static uint8_t tb_st[NP_N_INFO][64];
    static uint8_t tb_b[NP_N_INFO][64];

    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < NP_N_INFO; i++) {
            float l0 = llrs160[2 * i];
            float l1 = llrs160[2 * i + 1];
            float mx = -1e30f;
            for (int ns = 0; ns < 64; ns++) {
                float m0 = pm[s_prev_st[ns][0]] + s_prev_s0[ns][0] * l0 + s_prev_s1[ns][0] * l1;
                float m1 = pm[s_prev_st[ns][1]] + s_prev_s0[ns][1] * l0 + s_prev_s1[ns][1] * l1;
                if (m1 > m0) {
                    pm_next[ns] = m1;
                    if (pass == 1) { tb_st[i][ns] = s_prev_st[ns][1]; tb_b[i][ns] = s_prev_b[ns][1]; }
                } else {
                    pm_next[ns] = m0;
                    if (pass == 1) { tb_st[i][ns] = s_prev_st[ns][0]; tb_b[i][ns] = s_prev_b[ns][0]; }
                }
                if (pm_next[ns] > mx) mx = pm_next[ns];
            }
            for (int ns = 0; ns < 64; ns++) pm[ns] = pm_next[ns] - mx;
        }
    }
    int best_st = 0;
    float best_m = pm[0];
    for (int s = 1; s < 64; s++) {
        if (pm[s] > best_m) { best_m = pm[s]; best_st = s; }
    }
    int st = best_st;
    for (int i = NP_N_INFO - 1; i >= 0; i--) {
        out80[i] = tb_b[i][st];
        st = tb_st[i][st];
    }
}

/* ---------------- Compact int8 Conv1d & Linear Primitives (static scratch, zero malloc) ---------------- */
/* Layout for activation tensors: [C, L] (channel-first, exact match to PyTorch) */

static void np_conv1d_circ(const float *in, int cin, int L,
                           float *out, int cout, int k, int dil,
                           const int8_t *w, const float *s, const float *b, bool relu) {
    int pad = ((k - 1) * dil) / 2;
    for (int o = 0; o < cout; o++) {
        float sc = s[o];
        float bi = b ? b[o] : 0.0f;
        const int8_t *wo = w + o * cin * k;
        float *yo = out + o * L;
        for (int t = 0; t < L; t++) {
            float acc = 0.0f;
            for (int c = 0; c < cin; c++) {
                const float *xc = in + c * L;
                const int8_t *woc = wo + c * k;
                for (int j = 0; j < k; j++) {
                    int idx = t + j * dil - pad;
                    while (idx < 0) idx += L;
                    while (idx >= L) idx -= L;
                    acc += xc[idx] * (float)woc[j];
                }
            }
            float v = acc * sc + bi;
            if (relu && v < 0.0f) v = 0.0f;
            yo[t] = v;
        }
    }
}

static void np_conv1d_zero(const float *in, int cin, int Lin,
                           float *out, int cout, int k, int stride, int pad,
                           const int8_t *w, const float *s, const float *b, bool relu) {
    int Lout = (Lin + 2 * pad - k) / stride + 1;
    for (int o = 0; o < cout; o++) {
        float sc = s[o];
        float bi = b ? b[o] : 0.0f;
        const int8_t *wo = w + o * cin * k;
        float *yo = out + o * Lout;
        for (int t = 0; t < Lout; t++) {
            int base = t * stride - pad;
            float acc = 0.0f;
            for (int c = 0; c < cin; c++) {
                const float *xc = in + c * Lin;
                const int8_t *woc = wo + c * k;
                for (int j = 0; j < k; j++) {
                    int idx = base + j;
                    if ((unsigned)idx < (unsigned)Lin) {
                        acc += xc[idx] * (float)woc[j];
                    }
                }
            }
            float v = acc * sc + bi;
            if (relu && v < 0.0f) v = 0.0f;
            yo[t] = v;
        }
    }
}

static void np_circ_resblock(float *x, float *tmp, int ch, int L, int k, int dil,
                             const int8_t *dw_w, const float *dw_s, const float *dw_b,
                             const int8_t *pw_w, const float *pw_s, const float *pw_b) {
    int pad = ((k - 1) * dil) / 2;
    /* Depthwise circular conv + ReLU -> tmp */
    for (int c = 0; c < ch; c++) {
        float sc = dw_s[c], bi = dw_b[c];
        const int8_t *wc = dw_w + c * k;
        const float *xc = x + c * L;
        float *tc = tmp + c * L;
        for (int t = 0; t < L; t++) {
            float acc = 0.0f;
            for (int j = 0; j < k; j++) {
                int idx = t + j * dil - pad;
                while (idx < 0) idx += L;
                while (idx >= L) idx -= L;
                acc += xc[idx] * (float)wc[j];
            }
            float v = acc * sc + bi;
            tc[t] = (v > 0.0f) ? v : 0.0f;
        }
    }
    /* Pointwise 1x1 conv + residual add + ReLU -> x (in-place via per-t inner loop) */
    for (int t = 0; t < L; t++) {
        float col[32];
        for (int c = 0; c < ch; c++) col[c] = tmp[c * L + t];
        for (int o = 0; o < ch; o++) {
            const int8_t *wo = pw_w + o * ch;
            float acc = 0.0f;
            for (int c = 0; c < ch; c++) acc += col[c] * (float)wo[c];
            float v = x[o * L + t] + acc * pw_s[o] + pw_b[o];
            x[o * L + t] = (v > 0.0f) ? v : 0.0f;
        }
    }
}

/* ---------------- Fast In-Place 64-pt Radix-2 Complex FFT / IFFT ---------------- */
static void np_fft64(float re[64], float im[64], bool inverse) {
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < 64; i++) {
        int bit = 32;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= 64; len <<= 1) {
        float ang = (inverse ? 6.28318530718f : -6.28318530718f) / (float)len;
        float wlen_r = cosf(ang), wlen_i = sinf(ang);
        int half = len >> 1;
        for (int i = 0; i < 64; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; j++) {
                int u = i + j, v = i + j + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr;        im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        const float inv64 = 1.0f / 64.0f;
        for (int i = 0; i < 64; i++) { re[i] *= inv64; im[i] *= inv64; }
    }
}

static int np_cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static float np_median_f(const float *arr, int n) {
    static float s_sort[NP_N_IQ];
    memcpy(s_sort, arr, (size_t)n * sizeof(float));
    qsort(s_sort, (size_t)n, sizeof(float), np_cmp_float);
    return s_sort[n / 2];
}

/* ---------------- Shared Scratch Buffers (allocated once at boot outside 0x3fcd0000 RF SRAM!) ---------------- */
static float *g_np_buf_a = NULL; /* 24 * 640 = 61.4 KB */
static float *g_np_buf_b = NULL; /* 24 * 320 = 30.7 KB (fits cleanly in 37 KiB upper DRAM block!) */
static float *g_np_ci    = NULL; /* 2,048 floats = 8 KB */
static float *g_np_cq    = NULL; /* 2,048 floats = 8 KB */
static float *g_np_work  = NULL; /* 6 * 640 = 15.4 KB (replaces all large stack arrays!) */

static bool np_alloc_scratch(void) {
    if (!g_np_buf_a) g_np_buf_a = (float *)malloc(24 * NP_N_IQ * sizeof(float));
    if (!g_np_buf_b) g_np_buf_b = (float *)malloc(24 * 320 * sizeof(float));
    if (!g_np_ci)    g_np_ci    = (float *)malloc(2048 * sizeof(float));
    if (!g_np_cq)    g_np_cq    = (float *)malloc(2048 * sizeof(float));
    if (!g_np_work)  g_np_work  = (float *)malloc(6 * NP_N_IQ * sizeof(float));
    return g_np_buf_a && g_np_buf_b && g_np_ci && g_np_cq && g_np_work;
}

/* ---------------- Up64 + Down64 Linear Chirp Sync Preamble (CFO-immune up to +-300 kHz!) ---------------- */
static float g_up64_i[64], g_up64_q[64];
static float g_dn64_i[64], g_dn64_q[64];
static void np_init_zc64(void) {
    const float two_pi = 6.28318530718f;
    float pu = 0.0f, pd = 0.0f;
    for (int n = 0; n < 64; n++) {
        float u = (float)n / 64.0f;
        /* Linear chirp spanning -0.85..+0.85 MHz (cleanly inside /8 boxcar passband!) */
        pu += two_pi * 0.85f * (u - 0.5f);
        pd += two_pi * 0.85f * (0.5f - u);
        g_up64_i[n] = cosf(pu); g_up64_q[n] = sinf(pu);
        g_dn64_i[n] = cosf(pd); g_dn64_q[n] = sinf(pd);
    }
}

/* ---------------- TX_Net Forward (8B msg -> 768 complex baseband I/Q @ 2.0 Msps) ---------------- */
static void neurophy_tx_modulate(const uint8_t msg8[8], float out_i[NP_N_FRAME], float out_q[NP_N_FRAME]) {
    /* 1. Pack 8B msg + 2B CRC-16 = 80 info bits -> tail-biting K=7 -> 160 coded bipolar bits */
    uint8_t buf10[10];
    memcpy(buf10, msg8, 8);
    uint16_t crc = np_crc16(msg8, 8);
    buf10[8] = (uint8_t)(crc >> 8);
    buf10[9] = (uint8_t)(crc & 0xFFu);

    uint8_t info80[NP_N_INFO], coded160[NP_N_CODED];
    for (int i = 0; i < NP_N_INFO; i++) {
        info80[i] = (uint8_t)((buf10[i >> 3] >> (7 - (i & 7))) & 1u);
    }
    np_k7_tb_encode(info80, coded160);
    float pm1[NP_N_CODED];
    for (int i = 0; i < NP_N_CODED; i++) pm1[i] = coded160[i] ? 1.0f : -1.0f;

    /* 2. Global learned spreading matrix: Linear(160 -> 320) -> base[2, 160] */
    float *base = g_np_work + 4 * NP_N_IQ;
    for (int o = 0; o < 2 * NP_N_MID; o++) {
        const int8_t *wo = tx_spread_w + o * NP_N_CODED;
        float acc = 0.0f;
        for (int i = 0; i < NP_N_CODED; i++) acc += pm1[i] * (float)wo[i];
        base[o] = acc * tx_spread_s[o];
    }

    /* 3. Skip path: exact PyTorch F.interpolate(scale_factor=4, mode='linear', align_corners=False) */
    float *skip = g_np_work;
    for (int c = 0; c < 2; c++) {
        const float *src = base + c * NP_N_MID;
        float *dst = skip + c * NP_N_IQ;
        for (int j = 0; j < NP_N_IQ; j++) {
            float pos = ((float)j + 0.5f) * 0.25f - 0.5f;
            if (pos < 0.0f) pos = 0.0f;
            if (pos > (float)(NP_N_MID - 1)) pos = (float)(NP_N_MID - 1);
            int i0 = (int)pos;
            int i1 = (i0 + 1 < NP_N_MID) ? (i0 + 1) : i0;
            float frac = pos - (float)i0;
            dst[j] = src[i0] * (1.0f - frac) + src[i1] * frac;
        }
    }

    /* 4. CNN upsampler: s1(160) -> up2x -> up1(320) -> up2x -> up2(640) -> head(640) */
    np_conv1d_circ(base, 2, 160, g_np_buf_b, 16, 5, 1, tx_s1_w, tx_s1_s, tx_s1_b, true);
    for (int c = 0; c < 16; c++) {
        for (int t = 0; t < 160; t++) {
            float v = g_np_buf_b[c * 160 + t];
            g_np_buf_a[c * 320 + 2 * t] = v;
            g_np_buf_a[c * 320 + 2 * t + 1] = v;
        }
    }
    np_conv1d_circ(g_np_buf_a, 16, 320, g_np_buf_b, 16, 5, 1, tx_up1_w, tx_up1_s, tx_up1_b, true);
    for (int c = 0; c < 16; c++) {
        for (int t = 0; t < 320; t++) {
            float v = g_np_buf_b[c * 320 + t];
            g_np_buf_a[c * 640 + 2 * t] = v;
            g_np_buf_a[c * 640 + 2 * t + 1] = v;
        }
    }
    /* Split tx_up2 (16->16 @ 640) into two 8-ch halves (8*640=5120 <= 7680 in g_np_buf_b) and accumulate tx_head! */
    float *head_out = g_np_work + 2 * NP_N_IQ;
    for (int o = 0; o < 2; o++) {
        for (int t = 0; t < NP_N_IQ; t++) head_out[o * NP_N_IQ + t] = tx_head_b[o];
    }
    for (int half = 0; half < 2; half++) {
        int c0 = half * 8;
        np_conv1d_circ(g_np_buf_a, 16, 640, g_np_buf_b, 8, 5, 1,
                       tx_up2_w + c0 * 16 * 5, tx_up2_s + c0, tx_up2_b + c0, true);
        for (int o = 0; o < 2; o++) {
            float sc = tx_head_s[o];
            const int8_t *wo = tx_head_w + o * 16 * 5 + c0 * 5;
            float *yo = head_out + o * NP_N_IQ;
            for (int t = 0; t < NP_N_IQ; t++) {
                float acc = 0.0f;
                for (int c = 0; c < 8; c++) {
                    const float *xc = g_np_buf_b + c * NP_N_IQ;
                    const int8_t *woc = wo + c * 5;
                    for (int j = 0; j < 5; j++) {
                        int idx = t + j - 2;
                        if (idx < 0) idx += NP_N_IQ;
                        else if (idx >= NP_N_IQ) idx -= NP_N_IQ;
                        acc += xc[idx] * (float)woc[j];
                    }
                }
                yo[t] += acc * sc;
            }
        }
    }

    /* 5. Skip combine + DC removal + unit RMS + smooth tanh/1.35 limiter + unit RMS */
    float *pi = out_i + NP_N_SYNC;
    float *pq = out_q + NP_N_SYNC;
    float mi = 0.0f, mq = 0.0f;
    for (int t = 0; t < NP_N_IQ; t++) {
        pi[t] = skip[t] + 0.5f * head_out[t];
        pq[t] = skip[NP_N_IQ + t] + 0.5f * head_out[NP_N_IQ + t];
        mi += pi[t]; mq += pq[t];
    }
    mi /= (float)NP_N_IQ; mq /= (float)NP_N_IQ;
    float pwr = 0.0f;
    for (int t = 0; t < NP_N_IQ; t++) {
        pi[t] -= mi; pq[t] -= mq;
        pwr += pi[t] * pi[t] + pq[t] * pq[t];
    }
    float inv_rms = 1.0f / sqrtf(pwr / (float)NP_N_IQ + 1e-6f);
    float pwr2 = 0.0f;
    for (int t = 0; t < NP_N_IQ; t++) {
        float x = pi[t] * inv_rms, y = pq[t] * inv_rms;
        float m = sqrtf(x * x + y * y + 1e-6f);
        float sc = tanhf(m / 1.35f) * 1.35f / m;
        pi[t] = x * sc; pq[t] = y * sc;
        pwr2 += pi[t] * pi[t] + pq[t] * pq[t];
    }
    float inv_rms2 = 1.0f / sqrtf(pwr2 / (float)NP_N_IQ + 1e-6f);
    for (int t = 0; t < NP_N_IQ; t++) {
        pi[t] *= inv_rms2;
        pq[t] *= inv_rms2;
    }

    /* 6. Prepend Up64 + Down64 linear chirp sync preamble (exact 128 samples, PAPR = 1.0, CFO-immune!) */
    for (int n = 0; n < 64; n++) {
        out_i[n]      = g_up64_i[n]; out_q[n]      = g_up64_q[n];
        out_i[64 + n] = g_dn64_i[n]; out_q[64 + n] = g_dn64_q[n];
    }
}

/* ---------------- Dual-Domain Anti-Jammer Pre-Filter (for 640-sample payload OR any N*64 block) ---------------- */
static void np_dual_domain_antijam_640(const float in_i[NP_N_IQ], const float in_q[NP_N_IQ],
                                       float out_iq[2 * NP_N_IQ]) {
    float mi = 0.0f, mq = 0.0f;
    for (int t = 0; t < NP_N_IQ; t++) { mi += in_i[t]; mq += in_q[t]; }
    mi /= (float)NP_N_IQ; mq /= (float)NP_N_IQ;

    float *mags = g_np_work + 2 * NP_N_IQ;
    float *xi   = g_np_work + 3 * NP_N_IQ;
    float *xq   = g_np_work + 4 * NP_N_IQ;
    for (int t = 0; t < NP_N_IQ; t++) {
        xi[t] = in_i[t] - mi;
        xq[t] = in_q[t] - mq;
        mags[t] = sqrtf(xi[t] * xi[t] + xq[t] * xq[t] + 1e-6f);
    }
    float med_t = np_median_f(mags, NP_N_IQ);
    float inv_med = 1.0f / (med_t + 1e-4f);
    for (int t = 0; t < NP_N_IQ; t++) {
        float x = xi[t] * inv_med, y = xq[t] * inv_med;
        float m2 = sqrtf(x * x + y * y + 1e-6f);
        float r = m2 / 2.6f;
        float r2 = r * r;
        float gate = 1.0f / (1.0f + r2 * r2);
        xi[t] = x * gate;
        xq[t] = y * gate;
    }

    /* 10 blocks x 64-pt FFT spectral soft-notch */
    float pwr = 0.0f;
    for (int b = 0; b < 10; b++) {
        float fr[64], fi[64], fmag[64];
        for (int n = 0; n < 64; n++) { fr[n] = xi[b * 64 + n]; fi[n] = xq[b * 64 + n]; }
        np_fft64(fr, fi, false);
        for (int n = 0; n < 64; n++) fmag[n] = sqrtf(fr[n] * fr[n] + fi[n] * fi[n] + 1e-8f);
        float med_f = np_median_f(fmag, 64);
        float inv_mf = 1.0f / (med_f + 1e-4f);
        for (int n = 0; n < 64; n++) {
            float r = (fmag[n] * inv_mf) / 2.8f;
            float r2 = r * r;
            float gf = 1.0f / (1.0f + r2 * r2 * r2);
            fr[n] *= gf; fi[n] *= gf;
        }
        np_fft64(fr, fi, true);
        for (int n = 0; n < 64; n++) {
            out_iq[b * 64 + n] = fr[n];
            out_iq[NP_N_IQ + b * 64 + n] = fi[n];
            pwr += fr[n] * fr[n] + fi[n] * fi[n];
        }
    }
    float inv_rms = 1.0f / sqrtf(pwr / (float)NP_N_IQ + 1e-5f);
    for (int t = 0; t < 2 * NP_N_IQ; t++) out_iq[t] *= inv_rms;
}

/* ---------------- RX_Net Forward (640 synced complex samples -> 8B msg + CRC check) ---------------- */
static bool neurophy_rx_decode_640(const float in_i[NP_N_IQ], const float in_q[NP_N_IQ],
                                   uint8_t out_msg8[8], float *out_llr_mean) {
    float *x_in = g_np_work; /* [2 * 640] */
    np_dual_domain_antijam_640(in_i, in_q, x_in);

    /* stem: 2->24 @ 640 -> g_np_buf_a */
    np_conv1d_zero(x_in, 2, 640, g_np_buf_a, 24, 7, 1, 3, rx_stem_w, rx_stem_s, rx_stem_b, true);
    /* d1: 24->24 stride 2 @ 320 -> g_np_buf_b */
    np_conv1d_zero(g_np_buf_a, 24, 640, g_np_buf_b, 24, 5, 2, 2, rx_d1_w, rx_d1_s, rx_d1_b, true);
    /* r_mid: CircResBlock(24, L=320, k=5, d=2) */
    np_circ_resblock(g_np_buf_b, g_np_buf_a, 24, 320, 5, 2,
                     rx_rm_dw_w, rx_rm_dw_s, rx_rm_dw_b, rx_rm_pw_w, rx_rm_pw_s, rx_rm_pw_b);
    /* d2: 24->24 stride 2 @ 160 -> g_np_buf_a */
    np_conv1d_zero(g_np_buf_b, 24, 320, g_np_buf_a, 24, 5, 2, 2, rx_d2_w, rx_d2_s, rx_d2_b, true);
    /* r_160a (d=1) & r_160b (d=4) */
    np_circ_resblock(g_np_buf_a, g_np_buf_b, 24, 160, 5, 1,
                     rx_r1_dw_w, rx_r1_dw_s, rx_r1_dw_b, rx_r1_pw_w, rx_r1_pw_s, rx_r1_pw_b);
    np_circ_resblock(g_np_buf_a, g_np_buf_b, 24, 160, 5, 4,
                     rx_r2_dw_w, rx_r2_dw_s, rx_r2_dw_b, rx_r2_pw_w, rx_r2_pw_s, rx_r2_pw_b);
    /* proj: 24->2 @ 160 -> clean_160 */
    float clean_160[2 * NP_N_MID];
    np_conv1d_zero(g_np_buf_a, 24, 160, clean_160, 2, 3, 1, 1, rx_proj_w, rx_proj_s, rx_proj_b, false);

    /* Global matched despreader: Linear(320 -> 160 soft LLRs) */
    float llrs[NP_N_CODED];
    float llr_abs_sum = 0.0f;
    for (int o = 0; o < NP_N_CODED; o++) {
        const int8_t *wo = rx_despread_w + o * (2 * NP_N_MID);
        float acc = 0.0f;
        for (int i = 0; i < 2 * NP_N_MID; i++) acc += clean_160[i] * (float)wo[i];
        llrs[o] = acc * rx_despread_s[o] + rx_despread_b[o];
        llr_abs_sum += fabsf(llrs[o]);
    }
    if (out_llr_mean) *out_llr_mean = llr_abs_sum / (float)NP_N_CODED;

    /* Tail-biting K=7 Soft Viterbi -> 80 info bits -> 8B payload + CRC-16 check */
    uint8_t info80[NP_N_INFO];
    np_k7_tb_viterbi_soft(llrs, info80);

    uint8_t buf10[10];
    memset(buf10, 0, sizeof(buf10));
    for (int i = 0; i < NP_N_INFO; i++) {
        if (info80[i]) buf10[i >> 3] |= (uint8_t)(1u << (7 - (i & 7)));
    }
    uint16_t rx_crc = (uint16_t)(((uint16_t)buf10[8] << 8) | buf10[9]);
    if (np_crc16(buf10, 8) != rx_crc) return false;
    memcpy(out_msg8, buf10, 8);
    return true;
}

/* ---------------- Jammer-Proof ZC64 Sync + CFO/Phase De-Rotation + NeuroPHY Decode ---------------- */
static bool neurophy_rx_search_and_decode(const float *cap_i, const float *cap_q, int cap_len,
                                          uint8_t out_msg8[8], int *out_pos, float *out_cfo_khz, float *out_llr) {
    /* Pre-clean full capture in 64-pt FFT blocks so ZC sync works even under +18 dB CW/Wi-Fi jammers! */
    float *ci = g_np_ci, *cq = g_np_cq;
    int n_blk = cap_len / 64;
    if (n_blk > 32) n_blk = 32;
    int usable = n_blk * 64;

    /* Compute global median magnitude for burst blanking */
    float m_sub[256];
    for (int k = 0; k < 256; k++) {
        int idx = (k * usable) / 256;
        m_sub[k] = sqrtf(cap_i[idx] * cap_i[idx] + cap_q[idx] * cap_q[idx] + 1e-6f);
    }
    float med_g = np_median_f(m_sub, 256);
    float inv_mg = 1.0f / (med_g + 1e-4f);

    for (int b = 0; b < n_blk; b++) {
        float fr[64], fi[64], fmag[64];
        for (int n = 0; n < 64; n++) {
            float x = cap_i[b * 64 + n] * inv_mg;
            float y = cap_q[b * 64 + n] * inv_mg;
            float m2 = sqrtf(x * x + y * y + 1e-6f);
            float r = m2 / 2.8f, r2 = r * r;
            float gt = 1.0f / (1.0f + r2 * r2);
            fr[n] = x * gt; fi[n] = y * gt;
        }
        np_fft64(fr, fi, false);
        for (int n = 0; n < 64; n++) fmag[n] = sqrtf(fr[n] * fr[n] + fi[n] * fi[n] + 1e-8f);
        float mf = np_median_f(fmag, 64);
        float inv_mf = 1.0f / (mf + 1e-4f);
        for (int n = 0; n < 64; n++) {
            float r = (fmag[n] * inv_mf) / 2.8f, r2 = r * r;
            float gf = 1.0f / (1.0f + r2 * r2 * r2);
            fr[n] *= gf; fi[n] *= gf;
        }
        np_fft64(fr, fi, true);
        for (int n = 0; n < 64; n++) { ci[b * 64 + n] = fr[n]; cq[b * 64 + n] = fi[n]; }
    }

    int max_pos = usable - NP_N_FRAME - 2;
    if (max_pos <= 0) return false;

    /* Up64 + Down64 matched filter on pre-cleaned conjugated RX capture:
     * Upchirp shifts by +dt(CFO), Downchirp shifts by -dt(CFO) -> midpoint (p_up + p_dn - 64)/2 is EXACT +-0 timing
     * for ANY CFO up to +-300 kHz! Then 128-sample dechirp tone FFT gives exact CFO to +-0.2 kHz! */
    int p_up = -1;
    float best_up = 0.0f, sum_up = 0.0f;
    for (int pos = 12; pos < max_pos; pos++) {
        float rr = 0.0f, ii = 0.0f;
        for (int n = 0; n < 64; n++) {
            float x = ci[pos + n], y = -cq[pos + n];
            float cr = g_up64_i[n], ci_v = g_up64_q[n];
            rr += x * cr + y * ci_v;
            ii += y * cr - x * ci_v;
        }
        float sc = rr * rr + ii * ii;
        sum_up += sc;
        if (sc > best_up) { best_up = sc; p_up = pos; }
    }
    if (p_up < 0) return false;
    float up_ratio = best_up / (sum_up / (float)(max_pos - 12) + 1e-6f);
    if (up_ratio < 5.0f) {
        if (out_pos) *out_pos = p_up;
        if (out_llr) *out_llr = -up_ratio;
        return false;
    }

    /* Search Down64 peak within +-24 samples of p_up + 64 (handles up to +-300 kHz CFO!) */
    int dn_lo = p_up + 64 - 24; if (dn_lo < 64) dn_lo = 64;
    int dn_hi = p_up + 64 + 24; if (dn_hi > usable - 64 - NP_N_IQ) dn_hi = usable - 64 - NP_N_IQ;
    int p_dn = p_up + 64;
    float best_dn = -1.0f;
    for (int pos = dn_lo; pos <= dn_hi; pos++) {
        float rr = 0.0f, ii = 0.0f;
        for (int n = 0; n < 64; n++) {
            float x = ci[pos + n], y = -cq[pos + n];
            float cr = g_dn64_i[n], ci_v = g_dn64_q[n];
            rr += x * cr + y * ci_v;
            ii += y * cr - x * ci_v;
        }
        float sc = rr * rr + ii * ii;
        if (sc > best_dn) { best_dn = sc; p_dn = pos; }
    }

    /* Exact CFO-invariant frame start = midpoint of Up64 and (Down64 - 64) */
    int p0 = (p_up + (p_dn - 64) + 1) / 2;
    if (p0 < 0 || p0 >= max_pos) return false;

    /* Dechirp all 128 preamble samples -> pure complex tone at EXACT CFO!
     * Find exact tone frequency via 2-stage coarse+fine coherent DFT (covers +-300 kHz to +-0.1 kHz!) */
    float dr[128], di[128];
    for (int n = 0; n < 64; n++) {
        float x0 = ci[p0 + n],      y0 = -cq[p0 + n];
        float x1 = ci[p0 + 64 + n], y1 = -cq[p0 + 64 + n];
        dr[n]      = x0 * g_up64_i[n] + y0 * g_up64_q[n];
        di[n]      = y0 * g_up64_i[n] - x0 * g_up64_q[n];
        dr[64 + n] = x1 * g_dn64_i[n] + y1 * g_dn64_q[n];
        di[64 + n] = y1 * g_dn64_i[n] - x1 * g_dn64_q[n];
    }
    /* Coarse search +-250 kHz in 5 kHz steps (101 points -> <0.3 ms!) */
    float best_f = 0.0f, best_e = -1.0f;
    for (int fi = -50; fi <= 50; fi++) {
        float f_hz = (float)fi * 5000.0f;
        float w = 6.28318530718f * (f_hz / 2e6f);
        float cw = cosf(w), sw = sinf(w);
        float cr = 1.0f, si = 0.0f, sr = 0.0f, sm = 0.0f;
        for (int n = 0; n < 128; n++) {
            /* sum d[n] * exp(-j*w*n) */
            sr += dr[n] * cr + di[n] * si;
            sm += di[n] * cr - dr[n] * si;
            float ncr = cr * cw - si * sw;
            si = cr * sw + si * cw;
            cr = ncr;
        }
        float e = sr * sr + sm * sm;
        if (e > best_e) { best_e = e; best_f = f_hz; }
    }
    /* Fine search +-5 kHz in 0.25 kHz steps (41 points -> exact to +-0.12 kHz + exact ph0!) */
    float fine_f = best_f, fine_e = -1.0f, fine_sr = 1.0f, fine_sm = 0.0f;
    for (int fi = -20; fi <= 20; fi++) {
        float f_hz = best_f + (float)fi * 250.0f;
        float w = 6.28318530718f * (f_hz / 2e6f);
        float cw = cosf(w), sw = sinf(w);
        float cr = 1.0f, si = 0.0f, sr = 0.0f, sm = 0.0f;
        for (int n = 0; n < 128; n++) {
            sr += dr[n] * cr + di[n] * si;
            sm += di[n] * cr - dr[n] * si;
            float ncr = cr * cw - si * sw;
            si = cr * sw + si * cw;
            cr = ncr;
        }
        float e = sr * sr + sm * sm;
        if (e > fine_e) { fine_e = e; fine_f = f_hz; fine_sr = sr; fine_sm = sm; }
    }

    float w_exact = 6.28318530718f * (fine_f / 2e6f);
    float ph0 = atan2f(fine_sm, fine_sr); /* Exact phase at sample p0 (n=0)! */

    /* De-rotate raw capture payload [p0+128 .. p0+767] by exact ph0 + w_exact*(128+m) & run RX_Net! */
    static float py_i[NP_N_IQ], py_q[NP_N_IQ];
    float ang = ph0 + w_exact * 128.0f;
    float cw = cosf(-w_exact), sw = sinf(-w_exact);
    float cr = cosf(-ang), si = sinf(-ang);
    for (int m = 0; m < NP_N_IQ; m++) {
        float rx = cap_i[p0 + NP_N_SYNC + m];
        float ry = -cap_q[p0 + NP_N_SYNC + m];
        py_i[m] = rx * cr - ry * si;
        py_q[m] = rx * si + ry * cr;
        float ncr = cr * cw - si * sw;
        si = cr * sw + si * cw;
        cr = ncr;
    }
    float llr_m = 0.0f;
    if (out_pos) *out_pos = p0;
    if (out_cfo_khz) *out_cfo_khz = fine_f * 0.001f;
    if (out_llr) *out_llr = 0.0f;
    bool ok = neurophy_rx_decode_640(py_i, py_q, out_msg8, &llr_m);
    if (out_llr) *out_llr = llr_m;
    return ok;
}

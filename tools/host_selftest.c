/*
 * Host-side C99 end-to-end self-test for esp32-neurophy (TX_Net int8 -> Channel -> RX_Net int8 + Viterbi).
 * Compile & run:
 *   cc -O2 -Wall -Wextra -Isrc tools/host_selftest.c -lm -o /tmp/neurophy_selftest && /tmp/neurophy_selftest
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neurophy_core.h"

static uint32_t rng_state = 0x13572468u;
static float rand_u01(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)(rng_state >> 8) * (1.0f / 16777216.0f);
}
static float rand_gauss(void) {
    float u1 = rand_u01();
    if (u1 < 1e-6f) u1 = 1e-6f;
    float u2 = rand_u01();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

int main(void) {
    if (!np_alloc_scratch()) {
        fprintf(stderr, "np_alloc_scratch failed\n");
        return 1;
    }
    np_init_zc64();

    const int N_RX = 2047;
    float *rx_i = (float *)malloc((size_t)N_RX * sizeof(float));
    float *rx_q = (float *)malloc((size_t)N_RX * sizeof(float));
    float tx_i[NP_N_FRAME], tx_q[NP_N_FRAME];

    struct {
        const char *name;
        float cfo_khz;
        float snr_db;
        float cw_jsr_db;
        float burst_jsr_db;
    } cases[] = {
        {"Clean +74.0 kHz CFO (typical ESP32-to-ESP32)",  74.0f, 12.0f, -99.0f, -99.0f},
        {"Clean -118.5 kHz CFO (large crystal offset)", -118.5f, 10.0f, -99.0f, -99.0f},
        {"+16 dB CW Jammer +74 kHz CFO @ SNR=+4 dB",      74.0f,  4.0f,  16.0f, -99.0f},
        {"+16 dB 25% Wi-Fi Burst -74 kHz CFO @ SNR=+4",  -74.0f,  4.0f, -99.0f,  16.0f},
    };

    const int TRIALS = 15;
    int total_ok = 0, total_n = 0;

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        int ok = 0;
        for (int t = 0; t < TRIALS; t++) {
            char msg_buf[16];
            snprintf(msg_buf, sizeof(msg_buf), "TEST_%02d!", t);
            uint8_t msg[8];
            memcpy(msg, msg_buf, 8);
            neurophy_tx_modulate(msg, tx_i, tx_q);

            int start = 80 + (t * 47) % 900;
            float noise_std = powf(10.0f, -cases[c].snr_db / 20.0f) * 0.70710678f;
            float phi0 = rand_u01() * 2.0f * (float)M_PI;
            float w_cfo = 2.0f * (float)M_PI * (cases[c].cfo_khz * 1e3f) / 2.0e6f;

            for (int n = 0; n < N_RX; n++) {
                float si = 0.0f, sq = 0.0f;
                int k = n - start;
                if (k >= 0 && k < NP_N_FRAME) {
                    float ph = phi0 + w_cfo * (float)k;
                    float cp = cosf(ph), sp = sinf(ph);
                    /* Conjugate IQ convention matching ESP32-S3 RX path */
                    si = tx_i[k] * cp - tx_q[k] * sp;
                    sq = -(tx_i[k] * sp + tx_q[k] * cp);
                }
                rx_i[n] = si + noise_std * rand_gauss();
                rx_q[n] = sq + noise_std * rand_gauss();
            }

            if (cases[c].cw_jsr_db > -50.0f) {
                float cw_a = powf(10.0f, cases[c].cw_jsr_db / 20.0f);
                float w_cw = 2.0f * (float)M_PI * 350.0e3f / 2.0e6f;
                for (int n = 0; n < N_RX; n++) {
                    rx_i[n] += cw_a * cosf(w_cw * (float)n);
                    rx_q[n] += cw_a * sinf(w_cw * (float)n);
                }
            }
            if (cases[c].burst_jsr_db > -50.0f) {
                float ba = powf(10.0f, cases[c].burst_jsr_db / 20.0f) * 0.70710678f;
                int b0 = start + NP_N_SYNC + 120;
                int b1 = b0 + 160; /* 25% of 640-sample body */
                for (int n = b0; n < b1 && n < N_RX; n++) {
                    rx_i[n] += ba * rand_gauss();
                    rx_q[n] += ba * rand_gauss();
                }
            }

            uint8_t dec[8];
            int spos = 0;
            float cfo_est = 0.0f, llr = 0.0f;
            if (neurophy_rx_search_and_decode(rx_i, rx_q, N_RX, dec, &spos, &cfo_est, &llr) &&
                memcmp(dec, msg, 8) == 0) {
                ok++;
            }
        }
        printf("[%2d/%2d] %s\n", ok, TRIALS, cases[c].name);
        total_ok += ok;
        total_n += TRIALS;
    }

    printf("TOTAL: %d/%d (%.1f%%)\n", total_ok, total_n, 100.0f * total_ok / total_n);
    free(rx_i);
    free(rx_q);
    return (total_ok >= (total_n * 9) / 10) ? 0 : 1;
}

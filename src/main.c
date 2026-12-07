/*
 * esp32-neurophy — End-to-End Learned Neural PHY (TX_Net + RX_Net, int8 C99) on Bare ESP32-S3!
 * ZERO LoRa chip (no SX1262, no SX1280), ZERO external SDR — uses ONLY the ESP32-S3 2.4 GHz Wi-Fi RF SRAM!
 *
 * Includes BOTH protocols at identical 8B+CRC16 (80-bit) / 384.0 us / BW 2.0 MHz / equal-power budgets
 * for apples-to-apples over-the-air hardware battles:
 *   ntx / nrx : Learned Neural PHY (TX_Net + Dual-Domain Anti-Jammer + RX_Net int8 + Soft K=7 Viterbi)
 *   ltx / lrx : Classical LoRa CSS SF5 / BW 2.0 MHz baseline (hard-argmax 32-pt DFT dechirper)
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_phy_cert_test.h"
#include "esp_phy_init.h"
#include "esp_private/periph_ctrl.h"
#include "esp_rom_sys.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "heap_memory_layout.h"
#include "nvs_flash.h"
#include "soc/periph_defs.h"
#include "soc/soc.h"

#include "neurophy_core.h"

/* Reserve 64 KiB RF SRAM aperture at 0x3fcd0000 out of ESP-IDF heap/BSS */
#define RF_SRAM_BASE   0x3fcd0000u
#define RF_SRAM_END    0x3fce0000u
#define REG_SRAM_OWNER 0x600c101cu
#define REG_ADC_CTRL   0x60033d5cu
#define REG_PLAY_CTRL  0x60033d64u
#define REG_ADC_PACK   0x60033d90u

SOC_RESERVE_MEMORY_REGION(RF_SRAM_BASE, RF_SRAM_END, esp32s3_rf_sram_aperture);

/* Vendor PHY / ROM symbols from libphy.a & librftest.a */
extern void rom_pbus_debugmode(void);
extern void rom_pbus_workmode(void);
extern void rom_pbus_xpd_tx_on(unsigned, unsigned);
extern void rom_pbus_xpd_tx_off(void);
extern void rom_pbus_xpd_rx_on(unsigned);
extern void rom_pbus_xpd_rx_off(void);
extern void rom_set_txclk_en(unsigned);
extern void rom_set_rxclk_en(unsigned);
extern void rom_dac_rate_set(unsigned);
extern void rom_loopback_mode_en(unsigned);
extern void rom_set_loopback_gain(unsigned, unsigned, unsigned);
extern void force_txon_mode(unsigned, unsigned, unsigned);
extern void force_rx_gain(unsigned, unsigned, unsigned);
extern void stop_tx_tone(unsigned);
extern void set_chanfreq(unsigned, unsigned);
extern void set_rf_freq_offset(unsigned, unsigned, int);

int cmd_parse(char *cmd, char *name, int *argc, char **argv) {
    (void)cmd; (void)name; (void)argc; (void)argv;
    return -1;
}

static uint32_t g_owner_idle = 0;
typedef enum { RF_MODE_NONE = 0, RF_MODE_RX = 1, RF_MODE_TX = 2 } rf_mode_t;
static rf_mode_t g_rf_mode = RF_MODE_NONE;
static bool g_wifi_inited = false;

static inline void mem_fence(void) {
    __asm__ volatile("memw" ::: "memory");
}

static inline uint32_t pack_iq10(float i_val, float q_val) {
    int32_t ii = (int32_t)lrintf(i_val);
    int32_t qq = (int32_t)lrintf(q_val);
    if (ii > 511) ii = 511; else if (ii < -512) ii = -512;
    if (qq > 511) qq = 511; else if (qq < -512) qq = -512;
    return ((uint32_t)(ii & 0x3FF)) | (((uint32_t)(qq & 0x3FF)) << 10);
}

#define TX_TOTAL_SAMP   15360u /* 768 baseband @ 2Msps * 20 = 384.0 us @ 40 Msps (div by 256!) */
#define RX_CAPTURE_N    16380u /* 1,023.75 us @ 16 Msps */
#define RX_DECIM_N      (RX_CAPTURE_N / 8u) /* 2,047 samples @ 2.0 Msps */
#define TX_AMP_SCALE    180.0f /* Equal unit-RMS scaling for BOTH NeuroPHY and LoRa SF5! */

/* -------------------- Classical LoRa SF5 / BW 2.0 MHz Baseline (8B + CRC-16 = 80 bits) -------------------- */
#define LORA_M      32
#define LORA_N_PRE  6   /* 6 preamble upchirps + 2 SFD downchirps + 16 data (80 bits) = 24 syms = 384.0 us! */
#define LORA_N_SFD  2
#define LORA_N_DATA 16
#define LORA_N_SYMS 24

static float *g_rx_i = NULL;
static float *g_rx_q = NULL;
static float g_up_i[LORA_M], g_up_q[LORA_M];
static float g_dn_i[LORA_M], g_dn_q[LORA_M];
static float g_cos32[LORA_M], g_sin32[LORA_M];

static void init_tables(void) {
    bool mem_ok = np_alloc_scratch();
    g_rx_i = (float *)malloc(RX_DECIM_N * sizeof(float));
    g_rx_q = (float *)malloc(RX_DECIM_N * sizeof(float));
    printf("SCRATCH_ALLOC: %s (a=%p b=%p work=%p rx=%p)\n",
           (mem_ok && g_rx_i && g_rx_q) ? "OK" : "FAIL",
           (void *)g_np_buf_a, (void *)g_np_buf_b, (void *)g_np_work, (void *)g_rx_i);
    np_init_zc64();
    const float two_pi = 6.28318530718f;
    float ph_up = 0.0f, ph_dn = 0.0f;
    for (int n = 0; n < LORA_M; n++) {
        float u = (float)n / (float)LORA_M;
        ph_up += two_pi * (u - 0.5f);
        ph_dn += two_pi * (0.5f - u);
        g_up_i[n] = cosf(ph_up); g_up_q[n] = sinf(ph_up);
        g_dn_i[n] = cosf(ph_dn); g_dn_q[n] = sinf(ph_dn);
        float ang = -two_pi * (float)n / (float)LORA_M;
        g_cos32[n] = cosf(ang); g_sin32[n] = sinf(ang);
    }
}

static void lora_encode_msg8(const uint8_t msg8[8], uint8_t syms[LORA_N_DATA]) {
    static const uint8_t WHITEN[16] = {13, 27, 5, 19, 2, 30, 11, 22, 9, 17, 29, 4, 15, 25, 7, 21};
    uint8_t buf10[10];
    memcpy(buf10, msg8, 8);
    uint16_t crc = np_crc16(msg8, 8);
    buf10[8] = (uint8_t)(crc >> 8);
    buf10[9] = (uint8_t)(crc & 0xFFu);
    for (int s = 0; s < LORA_N_DATA; s++) {
        uint8_t v = 0;
        for (int b = 0; b < 5; b++) {
            int idx = s * 5 + b;
            uint8_t bit = (uint8_t)((buf10[idx >> 3] >> (7 - (idx & 7))) & 1u);
            v = (uint8_t)((v << 1) | bit);
        }
        syms[s] = (uint8_t)((v ^ WHITEN[s]) & 31u);
    }
}

static bool lora_decode_syms16(const uint8_t syms[LORA_N_DATA], uint8_t out8[8]) {
    static const uint8_t WHITEN[16] = {13, 27, 5, 19, 2, 30, 11, 22, 9, 17, 29, 4, 15, 25, 7, 21};
    uint8_t buf10[10];
    memset(buf10, 0, sizeof(buf10));
    for (int s = 0; s < LORA_N_DATA; s++) {
        uint8_t v = (uint8_t)((syms[s] ^ WHITEN[s]) & 31u);
        for (int b = 0; b < 5; b++) {
            int idx = s * 5 + b;
            if ((v >> (4 - b)) & 1u) buf10[idx >> 3] |= (uint8_t)(1u << (7 - (idx & 7)));
        }
    }
    uint16_t rx_crc = (uint16_t)(((uint16_t)buf10[8] << 8) | buf10[9]);
    if (np_crc16(buf10, 8) != rx_crc) return false;
    memcpy(out8, buf10, 8);
    return true;
}

static int dechirp_bin32(int pos, const float *ref_i, const float *ref_q, float *out_peak, float *out_mean) {
    float di[LORA_M], dq[LORA_M];
    for (int n = 0; n < LORA_M; n++) {
        float xi = g_rx_i[pos + n], xq = g_rx_q[pos + n];
        float ri = ref_i[n], rq = ref_q[n];
        di[n] = xi * ri - xq * rq;
        dq[n] = xi * rq + xq * ri;
    }
    float best_e = -1.0f, tot_e = 0.0f;
    int best_k = 0;
    for (int k = 0; k < LORA_M; k++) {
        float re = 0.0f, im = 0.0f;
        int idx = 0;
        for (int n = 0; n < LORA_M; n++) {
            float c = g_cos32[idx], s = g_sin32[idx];
            re += di[n] * c - dq[n] * s;
            im += di[n] * s + dq[n] * c;
            idx = (idx + k) & 31;
        }
        float e = re * re + im * im;
        tot_e += e;
        if (e > best_e) { best_e = e; best_k = k; }
    }
    if (out_peak) *out_peak = best_e;
    if (out_mean) *out_mean = (tot_e - best_e) / (float)(LORA_M - 1);
    return best_k;
}

static bool demodulate_lora_sf5(uint8_t out8[8], float *out_snr_db, int *out_pos) {
    int max_sfd = (int)RX_DECIM_N - (LORA_N_SFD + LORA_N_DATA) * LORA_M - 2;
    for (int conj = 0; conj < 2; conj++) {
        if (conj == 1) {
            for (unsigned k = 0; k < RX_DECIM_N; k++) g_rx_q[k] = -g_rx_q[k];
        }
        float best_score = 0.0f;
        int best_sfd_pos = -1;
        for (int pos = LORA_N_PRE * LORA_M; pos < max_sfd; pos += 4) {
            float p0, m0, p1, m1;
            dechirp_bin32(pos, g_up_i, g_up_q, &p0, &m0);
            dechirp_bin32(pos + LORA_M, g_up_i, g_up_q, &p1, &m1);
            float sc = (p0 / (m0 + 1e-3f)) + (p1 / (m1 + 1e-3f));
            if (sc > best_score) { best_score = sc; best_sfd_pos = pos; }
        }
        if (best_sfd_pos < 0 || best_score < 12.0f) continue;

        for (int delta = -6; delta <= 6; delta++) {
            int sp = best_sfd_pos + delta;
            if (sp < 0 || sp + (LORA_N_SFD + LORA_N_DATA) * LORA_M >= (int)RX_DECIM_N) continue;
            float p_sfd, m_sfd;
            int sfd_bin = dechirp_bin32(sp, g_up_i, g_up_q, &p_sfd, &m_sfd);
            int ds = sp + LORA_N_SFD * LORA_M;
            uint8_t raw_bins[LORA_N_DATA];
            float snr_sum = 0.0f;
            for (int s = 0; s < LORA_N_DATA; s++) {
                float pk, mn;
                raw_bins[s] = (uint8_t)dechirp_bin32(ds + s * LORA_M, g_dn_i, g_dn_q, &pk, &mn);
                snr_sum += 10.0f * log10f(pk / (mn + 1e-6f));
            }
            static const int SIGNS[2] = { -1, +1 };
            static const int OFFS[5]  = { 0, 1, -1, 2, -2 };
            for (int si = 0; si < 2; si++) {
                for (int oi = 0; oi < 5; oi++) {
                    uint8_t syms[LORA_N_DATA];
                    for (int s = 0; s < LORA_N_DATA; s++) {
                        syms[s] = (uint8_t)((raw_bins[s] + SIGNS[si] * sfd_bin + OFFS[oi] + 64) & 31);
                    }
                    if (lora_decode_syms16(syms, out8)) {
                        *out_snr_db = snr_sum / (float)LORA_N_DATA;
                        *out_pos = sp;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

/* -------------------- TX SRAM Writers (NeuroPHY & LoRa SF5) -------------------- */
static void synthesize_neurophy_sram(const uint8_t msg8[8], float *out_ms) {
    static float bb_i[NP_N_FRAME], bb_q[NP_N_FRAME];
    int64_t t0 = esp_timer_get_time();
    neurophy_tx_modulate(msg8, bb_i, bb_q);
    if (out_ms) *out_ms = (float)(esp_timer_get_time() - t0) * 0.001f;

    REG_WRITE(REG_SRAM_OWNER, g_owner_idle);
    mem_fence();
    volatile uint32_t *dst = (volatile uint32_t *)RF_SRAM_BASE;
    /* Smooth 20x linear interpolation: 768 baseband @ 2.0 Msps -> 15,360 IQ10 @ 40.0 Msps */
    size_t idx = 0;
    for (int n = 0; n < NP_N_FRAME; n++) {
        int n1 = (n + 1 < NP_N_FRAME) ? (n + 1) : 0;
        float i0 = bb_i[n], q0 = bb_q[n];
        float di = (bb_i[n1] - i0) * 0.05f;
        float dq = (bb_q[n1] - q0) * 0.05f;
        for (int k = 0; k < 20; k++) {
            dst[idx++] = pack_iq10(TX_AMP_SCALE * (i0 + di * (float)k),
                                   TX_AMP_SCALE * (q0 + dq * (float)k));
        }
    }
    mem_fence();
}

static void synthesize_lora_sram(const uint8_t msg8[8]) {
    uint8_t syms[LORA_N_DATA];
    lora_encode_msg8(msg8, syms);
    REG_WRITE(REG_SRAM_OWNER, g_owner_idle);
    mem_fence();
    volatile uint32_t *dst = (volatile uint32_t *)RF_SRAM_BASE;
    const float fs = 40e6f, bw = 2.0e6f, two_pi = 6.28318530718f;
    float phase = 0.0f;
    size_t idx = 0;
    for (int sym_i = 0; sym_i < LORA_N_SYMS; sym_i++) {
        bool is_down = (sym_i >= LORA_N_PRE && sym_i < LORA_N_PRE + LORA_N_SFD);
        int s_val = (sym_i < LORA_N_PRE + LORA_N_SFD) ? 0 : (int)syms[sym_i - LORA_N_PRE - LORA_N_SFD];
        float s_frac = (float)s_val / (float)LORA_M;
        for (int n = 0; n < 640; n++) {
            float u = (float)n / 640.0f;
            float f_inst;
            if (is_down) f_inst = bw * (0.5f - u);
            else {
                float p = u + s_frac;
                if (p >= 1.0f) p -= 1.0f;
                f_inst = bw * (p - 0.5f);
            }
            phase += two_pi * (f_inst / fs);
            if (phase > 3.14159265f) phase -= two_pi;
            else if (phase < -3.14159265f) phase += two_pi;
            dst[idx++] = pack_iq10(TX_AMP_SCALE * cosf(phase), TX_AMP_SCALE * sinf(phase));
        }
    }
    mem_fence();
}

/* -------------------- ESP32-S3 RF Bring-Up (Virgin TX & Promiscuous RX) -------------------- */
static void rf_stop_tx_regs(void) {
    REG_WRITE(REG_PLAY_CTRL, 0);
    REG_WRITE(REG_ADC_CTRL, 0);
    stop_tx_tone(0);
    force_txon_mode(0, 0, 0);
    rom_loopback_mode_en(0);
    rom_pbus_xpd_tx_off();
    rom_pbus_xpd_rx_off();
    rom_set_txclk_en(0);
    rom_set_rxclk_en(0);
    rom_pbus_workmode();
    REG_WRITE(REG_SRAM_OWNER, g_owner_idle);
    mem_fence();
}

static void rf_enter_rx_mode(void) {
    if (g_rf_mode == RF_MODE_RX) return;
    if (g_rf_mode == RF_MODE_TX) rf_stop_tx_regs();
    if (!g_wifi_inited) {
        wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
        cfg.nvs_enable = false;
        cfg.static_rx_buf_num = 4;
        cfg.dynamic_rx_buf_num = 8;
        cfg.dynamic_tx_buf_num = 8;
        ESP_ERROR_CHECK(esp_wifi_init(&cfg));
        ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_start());
        ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
        ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
        ESP_ERROR_CHECK(esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE));
        g_wifi_inited = true;
    }
    g_owner_idle = REG_READ(REG_SRAM_OWNER) & ~15u;
    g_rf_mode = RF_MODE_RX;
}

static void rf_enter_tx_mode(void) {
    if (g_rf_mode == RF_MODE_TX) return;
    if (g_wifi_inited) {
        esp_wifi_set_promiscuous(false);
        esp_wifi_stop();
        esp_wifi_deinit();
        g_wifi_inited = false;
    } else {
        wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
        cfg.nvs_enable = false;
        cfg.static_rx_buf_num = 4;
        cfg.dynamic_rx_buf_num = 8;
        cfg.dynamic_tx_buf_num = 8;
        ESP_ERROR_CHECK(esp_wifi_init(&cfg));
        ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_start());
        ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
        ESP_ERROR_CHECK(esp_wifi_stop());
        ESP_ERROR_CHECK(esp_wifi_deinit());
    }
    esp_wifi_power_domain_on();
    periph_module_enable(PERIPH_WIFI_MODULE);
    esp_phy_enable(PHY_MODEM_WIFI);
    esp_phy_rftest_config(1);
    esp_phy_rftest_init();
    esp_phy_tx_contin_en(false);
    esp_phy_cbw40m_en(false);
    g_owner_idle = REG_READ(REG_SRAM_OWNER) & ~15u;
    rf_stop_tx_regs();
    g_rf_mode = RF_MODE_TX;
}

static unsigned nearest_wifi_ch(unsigned mhz) {
    if (mhz <= 2412) return 1;
    if (mhz >= 2472) return 13;
    return (mhz - 2412 + 2) / 5 + 1;
}

static bool is_std_wifi_mhz(unsigned mhz) {
    return (mhz >= 2412 && mhz <= 2472 && (mhz - 2412) % 5 == 0) || mhz == 2484;
}

static void tune_arbitrary_mhz(unsigned mhz) {
    bool is_std = is_std_wifi_mhz(mhz);
    set_chanfreq(is_std ? mhz : 2412, 0);
    if (!is_std) set_rf_freq_offset(0, mhz, 0);
}

static void rf_tx_sram_play(unsigned freq_mhz, unsigned dur_ms, unsigned backoff_qdb) {
    unsigned ch = nearest_wifi_ch(freq_mhz);
    unsigned dac_clock = 1; /* 40 Msps */
    set_chanfreq(2412 + 5 * (ch - 1), 0);
    stop_tx_tone(0);
    rom_pbus_debugmode();
    rom_set_txclk_en(1);
    rom_dac_rate_set(dac_clock);
    rom_pbus_xpd_tx_on(0, 128);
    rom_set_rxclk_en(1);
    rom_set_loopback_gain(0, 0x104, 128);
    rom_loopback_mode_en(1);
    force_txon_mode(1, 0, 10);
    esp_rom_delay_us(20);
    rom_loopback_mode_en(0);

    esp_phy_wifi_tx_tone(1, ch, backoff_qdb);
    if (!is_std_wifi_mhz(freq_mhz)) set_rf_freq_offset(0, freq_mhz, 0);

    rom_set_txclk_en(1);
    rom_set_rxclk_en(0);
    rom_dac_rate_set(dac_clock);
    REG_CLR_BIT(0x60006040, BIT(18));
    REG_CLR_BIT(0x60006044, BIT(18));
    REG_CLR_BIT(0x6000604c, BIT(18));

    REG_WRITE(REG_ADC_CTRL, 0);
    REG_WRITE(REG_PLAY_CTRL, 0);
    REG_WRITE(REG_SRAM_OWNER, g_owner_idle | 4u);

    uint32_t count = TX_TOTAL_SAMP;
    uint32_t ctrl = count | ((count & 255u) << 20) | BIT(19);
    REG_WRITE(REG_PLAY_CTRL, ctrl);
    mem_fence();
    REG_WRITE(REG_PLAY_CTRL, ctrl | BIT(31));
    mem_fence();

    vTaskDelay(pdMS_TO_TICKS(dur_ms));
    rf_stop_tx_regs();
}

static bool rf_rx_prepare(unsigned freq_mhz, unsigned gain_code) {
    rf_enter_rx_mode();
    tune_arbitrary_mhz(freq_mhz);
    stop_tx_tone(1);
    rom_pbus_workmode();
    rom_pbus_xpd_tx_off();
    rom_pbus_xpd_rx_on(1);
    rom_set_rxclk_en(1);
    esp_rom_delay_us(3000);
    force_rx_gain(1, gain_code, 0);
    return true;
}

static bool rf_rx_capture_16msps(void) {
    volatile uint32_t *buf = (volatile uint32_t *)RF_SRAM_BASE;
    for (unsigned j = 0; j < RX_CAPTURE_N; j++) buf[j] = 0xa5a0055au;
    uint32_t owner = REG_READ(REG_SRAM_OWNER);
    int64_t t0 = esp_timer_get_time();

    REG_WRITE(REG_ADC_CTRL, 0);
    REG_WRITE(REG_ADC_PACK, 0u | (1u << 6) | (2u << 12) | (3u << 18));
    REG_WRITE(REG_SRAM_OWNER, (owner & ~15u) | 4u);
    uint32_t ctrl = 0x80000000u | (1u << 16) | RX_CAPTURE_N;
    REG_WRITE(REG_ADC_CTRL, ctrl);
    REG_WRITE(REG_ADC_CTRL, ctrl | (1u << 19));
    REG_WRITE(REG_ADC_CTRL, ctrl);
    while (!(REG_READ(REG_ADC_CTRL) & (1u << 18)) && (esp_timer_get_time() - t0) < 25000) {}
    bool ok = (REG_READ(REG_ADC_CTRL) & (1u << 18)) != 0;
    REG_WRITE(REG_ADC_CTRL, 0);
    REG_WRITE(REG_SRAM_OWNER, owner);
    mem_fence();
    if (!ok || (buf[0] == 0xa5a0055au && buf[100] == 0xa5a0055au)) return false;

    float sum_i = 0.0f, sum_q = 0.0f;
    for (unsigned k = 0; k < RX_DECIM_N; k++) {
        int32_t ai = 0, aq = 0;
        for (unsigned j = 0; j < 8; j++) {
            uint32_t w = buf[k * 8u + j];
            ai += (int16_t)((int16_t)(w << 6) >> 6);
            aq += (int16_t)((int16_t)((w >> 10) << 6) >> 6);
        }
        g_rx_i[k] = (float)ai * 0.125f;
        g_rx_q[k] = (float)aq * 0.125f;
        sum_i += g_rx_i[k];
        sum_q += g_rx_q[k];
    }
    float mi = sum_i / (float)RX_DECIM_N, mq = sum_q / (float)RX_DECIM_N;
    for (unsigned k = 0; k < RX_DECIM_N; k++) { g_rx_i[k] -= mi; g_rx_q[k] -= mq; }
    return true;
}

void app_main(void) {
    uart_config_t ucfg = {
        .baud_rate = 115200, .data_bits = UART_DATA_8_BITS, .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1, .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
    };
    uart_param_config(UART_NUM_0, &ucfg);
    uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0);

    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        e = nvs_flash_init();
    }
    ESP_ERROR_CHECK(e);
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    init_tables();

    printf("\n====================================================================\n");
    printf("  esp32-neurophy READY! (End-to-End Neural PHY + LoRa SF5 Baseline)\n");
    printf("  TX_Net + RX_Net (int8) ON-CHIP — ZERO LoRa silicon, ZERO SDR!\n");
    printf("  Commands:\n");
    printf("    ntx <mhz> <dur_ms> <msg8> [bo]  (Neural PHY TX on-chip!)\n");
    printf("    nrx <mhz> <snaps> <gain>        (Neural PHY RX on-chip!)\n");
    printf("    ltx <mhz> <dur_ms> <msg8> [bo]  (LoRa SF5 baseline TX)\n");
    printf("    lrx <mhz> <snaps> <gain>        (LoRa SF5 baseline RX)\n");
    printf("    ping | reboot\n");
    printf("====================================================================\n");
    fflush(stdout);

    char line[160];
    int pos = 0;
    while (1) {
        uint8_t ch;
        if (uart_read_bytes(UART_NUM_0, &ch, 1, pdMS_TO_TICKS(50)) <= 0) continue;
        if (ch == '\r' || ch == '\n') {
            if (pos == 0) continue;
            line[pos] = '\0';
            pos = 0;

            if (strncmp(line, "ntx ", 4) == 0) {
                unsigned mhz = 2479, dur = 3000, bo = 40;
                char mb[32] = {0};
                if (sscanf(line + 4, "%u %u %31s %u", &mhz, &dur, mb, &bo) >= 3) {
                    uint8_t m8[8]; memset(m8, ' ', 8);
                    size_t ml = strlen(mb); if (ml > 8) ml = 8;
                    memcpy(m8, mb, ml);
                    float enc_ms = 0.0f;
                    rf_enter_tx_mode();
                    rf_stop_tx_regs();
                    synthesize_neurophy_sram(m8, &enc_ms);
                    printf("NTX_START mhz=%u dur=%u bo=%u txnet_ms=%.1f msg='%.8s'\n", mhz, dur, bo, enc_ms, (const char *)m8);
                    fflush(stdout);
                    rf_tx_sram_play(mhz, dur, bo);
                    printf("NTX_DONE\n");
                }
            } else if (strncmp(line, "nrx ", 4) == 0) {
                unsigned mhz = 2479, snaps = 20, gain = 40;
                sscanf(line + 4, "%u %u %u", &mhz, &snaps, &gain);
                rf_rx_prepare(mhz, gain);
                printf("NRX_SCAN mhz=%u snaps=%u gain=%u\n", mhz, snaps, gain);
                fflush(stdout);
                int hits = 0;
                for (unsigned k = 0; k < snaps; k++) {
                    if (!rf_rx_capture_16msps()) continue;
                    uint8_t out8[8];
                    int spos = 0;
                    float cfo_khz = 0.0f, llr = 0.0f;
                    int64_t t0 = esp_timer_get_time();
                    bool ok = neurophy_rx_search_and_decode(g_rx_i, g_rx_q, (int)RX_DECIM_N, out8, &spos, &cfo_khz, &llr);
                    float dec_ms = (float)(esp_timer_get_time() - t0) * 0.001f;
                    if (ok) {
                        hits++;
                        printf("NEUROPHY_RX_OK snap=%u pos=%d cfo=%+.2fkHz llr=%.2f ms=%.1f msg='%.8s'\n",
                               k, spos, cfo_khz, llr, dec_ms, (const char *)out8);
                        fflush(stdout);
                    } else if (k == 0) {
                        printf("NRX_DBG snap=0 pos=%d cfo=%+.2fkHz best_llr=%.2f ms=%.1f\n",
                               spos, cfo_khz, llr, dec_ms);
                        fflush(stdout);
                    }
                }
                printf("NRX_DONE hits=%d/%u\n", hits, snaps);
            } else if (strncmp(line, "ltx ", 4) == 0) {
                unsigned mhz = 2479, dur = 3000, bo = 40;
                char mb[32] = {0};
                if (sscanf(line + 4, "%u %u %31s %u", &mhz, &dur, mb, &bo) >= 3) {
                    uint8_t m8[8]; memset(m8, ' ', 8);
                    size_t ml = strlen(mb); if (ml > 8) ml = 8;
                    memcpy(m8, mb, ml);
                    rf_enter_tx_mode();
                    rf_stop_tx_regs();
                    synthesize_lora_sram(m8);
                    printf("LTX_START mhz=%u dur=%u bo=%u msg='%.8s'\n", mhz, dur, bo, (const char *)m8);
                    fflush(stdout);
                    rf_tx_sram_play(mhz, dur, bo);
                    printf("LTX_DONE\n");
                }
            } else if (strncmp(line, "lrx ", 4) == 0) {
                unsigned mhz = 2479, snaps = 20, gain = 40;
                sscanf(line + 4, "%u %u %u", &mhz, &snaps, &gain);
                rf_rx_prepare(mhz, gain);
                printf("LRX_SCAN mhz=%u snaps=%u gain=%u\n", mhz, snaps, gain);
                fflush(stdout);
                int hits = 0;
                for (unsigned k = 0; k < snaps; k++) {
                    if (!rf_rx_capture_16msps()) continue;
                    uint8_t out8[8];
                    float snr = 0.0f;
                    int spos = 0;
                    if (demodulate_lora_sf5(out8, &snr, &spos)) {
                        hits++;
                        printf("LORA_RX_OK snap=%u pos=%d snr=%.1fdB msg='%.8s'\n",
                               k, spos, snr, (const char *)out8);
                        fflush(stdout);
                    }
                }
                printf("LRX_DONE hits=%d/%u\n", hits, snaps);
            } else if (strncmp(line, "dump ", 5) == 0) {
                unsigned mhz = 2479, gain = 45;
                sscanf(line + 5, "%u %u", &mhz, &gain);
                rf_rx_prepare(mhz, gain);
                if (rf_rx_capture_16msps()) {
                    printf("DUMP_BEGIN %u\n", (unsigned)RX_DECIM_N);
                    for (unsigned k = 0; k < RX_DECIM_N; k++) {
                        printf("%d,%d ", (int)lrintf(g_rx_i[k]), (int)lrintf(g_rx_q[k]));
                        if ((k & 15u) == 15u) printf("\n");
                    }
                    printf("\nDUMP_END\n");
                } else {
                    printf("ERR capture\n");
                }
            } else if (strcmp(line, "ping") == 0) {
                printf("PONG\n");
            } else if (strcmp(line, "reboot") == 0) {
                printf("REBOOTING\n");
                fflush(stdout);
                vTaskDelay(pdMS_TO_TICKS(50));
                esp_restart();
            }
            fflush(stdout);
        } else if (pos < (int)sizeof(line) - 1) {
            line[pos++] = (char)ch;
        }
    }
}

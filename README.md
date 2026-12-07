# esp32-neurophy

**An end-to-end learned neural physical layer (`TX_Net` + Dual-Domain Anti-Jammer + `RX_Net`, `115.5 KB int8` C99) running live over the air between two bare `$3` ESP32-S3 boards — with zero LoRa silicon and zero external SDR.**

Instead of implementing a textbook modulation scheme, `esp32-neurophy` trains a neural transmitter and receiver jointly through a differentiable digital twin of the ESP32-S3 2.4 GHz Wi-Fi RF front-end (boxcar `/8` sinc response, Rapp PA saturation, multipath, crystal CFO, AWGN, narrowband CW/BLE jammers, and 25% Wi-Fi burst collisions), quantizes both networks to `int8`, and streams the neural-invented I/Q waveform straight out of internal Wi-Fi RF SRAM (`0x3fcd0000`).

Both **NeuroPHY v3 (`int8`)** and an equal-budget classical **LoRa SF5 / BW 2.0 MHz** transceiver (`80` info bits = `8B + CRC-16`, `384.0 µs`, `2.0 MHz`, equal TX power) live in the same firmware for apples-to-apples over-the-air hardware battles.

![Real USRP B200mini capture of bare ESP32-S3 radiating the neural-invented 2.479 GHz waveform](assets/neurophy_waveform_2479mhz.svg)

---

## Live Over-the-Air Hardware Battle vs LoRa SF5

All hardware numbers below were recorded over the air between two stock ESP32-S3 boards (**Node A** and **Node B**) using only their built-in 2.4 GHz Wi-Fi DAC/ADC RF SRAM (`0x3fcd0000`). Interference was injected over the air by an Ettus USRP B200mini on `2479 MHz` (LoRaWAN WW2G4 Ch 3, off-Wi-Fi).

![NeuroPHY v3 int8 vs Classical LoRa SF5 — Live OTA Jammer Battle and Zero-CFO Simulation](assets/jammer_battle_2479mhz.svg)

### 1. Live OTA Jammer Battle @ `2479 MHz` (`Node A TX → Node B RX`, `bo=40`, `gain=55`)

| Scenario (Real USRP B200mini Interference) | Classical LoRa SF5 | **NeuroPHY v3 (`int8` on-chip)** |
|---|---:|---:|
| Clean Air (No Jammer)* | `1/15 (6.7%)` | **`15/15 (100.0%)`** |
| CW `+350 kHz` Jammer (`gain=55 dB`) | `4/15 (26.7%)` | **`14/15 (93.3%)`** |
| CW `+350 kHz` Jammer (`gain=65 dB`) | `7/15 (46.7%)` | **`15/15 (100.0%)`** |
| CW `+350 kHz` Jammer (`gain=73 dB`) | `2/15 (13.3%)` | **`15/15 (100.0%)`** |
| CW `+350 kHz` Jammer (`gain=80 dB`) | `2/15 (13.3%)` | **`13/15 (86.7%)`** |
| 25% Wideband Wi-Fi Burst (`gain=68 dB`) | `1/15 (6.7%)` | **`13/15 (86.7%)`** |
| 25% Wideband Wi-Fi Burst (`gain=78 dB`) | `2/15 (13.3%)` | **`13/15 (86.7%)`** |
| **Total across all 7 live rounds** | **`19/105 (18.1%)`** | **`98/105 (93.3%)`** |

> **\*Honest note on Clean Air:** Two stock `$3` ESP32-S3 crystals sit **`±71–74 kHz`** apart at `2.479 GHz` (`~30 ppm`). On an uncompensated 32-bin integer-FFT LoRa SF5 demodulator (`62.5 kHz/bin`), `74 kHz` is `1.18` bins of fractional leakage, which hurt the LoRa baseline even before jamming started. NeuroPHY's `Up64 + Down64` chirp tracker removes `±300 kHz` CFO to `±0.12 kHz` before `RX_Net`. In the **zero-CFO controlled simulation** below (where ideal LoRa starts at `100.0%`), classical LoRa SF5 still collapses to **`0.0%`** at `+12 dB` CW and `+18 dB` 25% Wi-Fi burst while quantized `int8` NeuroPHY holds **`92.5–99.8%`**.

### 2. Bidirectional Bare ESP32-S3 ↔ Bare ESP32-S3 Links (No USRP, No LoRa Chip)

On-chip latency on a single ESP32-S3 @ `240 MHz`: **`TX_Net = 219.9 ms`**, **`RX_Net = 254.7 ms`** (pure C99, zero external accelerators).

| Direction | Frequency | Band | Decoded Payload (`CRC-16 OK`) | Measured Crystal CFO | Mean `\|LLR\|` | Hits |
|---|---:|---|---|---:|---:|---:|
| **Node B → Node A** | `2479 MHz` | LoRaWAN WW2G4 Ch 3 | `NEURO_OK` | `-71.25 kHz` | `5.87` | **`9/10`** |
| **Node B → Node A** | `2472 MHz` | Wi-Fi Ch 13 | `AI_RADIO` | `-72.50 kHz` | `5.83` | **`6/10`** |
| **Node B → Node A** | `2380 MHz` | 13 cm Amateur | `13CM_AI!` | `-70.75 kHz` | `6.41` | **`9/10`** |
| **Node A → Node B** | `2479 MHz` | LoRaWAN WW2G4 Ch 3 | `BARE_NN!` | `+74.25 kHz` | `6.44` | **`10/10`** |
| **Node A → Node B** | `2472 MHz` | Wi-Fi Ch 13 | `NEURO_AB` | `+73.75 kHz` | `6.42` | **`9/10`** |

```text
>>> Node A (ntx 2479 MHz bo=40 msg='BARE_NN!') ===> Node B (nrx 2479 MHz snaps=10 gain=45) <<<
  [RX] NEUROPHY_RX_OK snap=0 pos=127 cfo=+74.25kHz llr=6.44 ms=254.7 msg='BARE_NN!'
  [RX] NEUROPHY_RX_OK snap=1 pos=374 cfo=+74.25kHz llr=6.39 ms=254.7 msg='BARE_NN!'
  ...
  [RX] NRX_DONE hits=10/10
```

### 3. Zero-CFO Simulation Benchmark (`int8` NeuroPHY v3 vs Ideal LoRa SF5, 400 trials/pt)

| Interference Test (`SNR = +4 dB`) | Ideal LoRa SF5 (`0 Hz` CFO) | **NeuroPHY v3 (`int8` + timing/CFO jitter)** |
|---|---:|---:|
| Narrowband CW Jammer `JSR = +8 dB` | `42.0%` | **`100.0%`** |
| Narrowband CW Jammer `JSR = +12 dB` | `0.0%` | **`99.8%`** |
| Narrowband CW Jammer `JSR = +16 dB` | `0.0%` | **`97.5%`** |
| Narrowband CW Jammer `JSR = +20 dB` | `0.0%` | **`92.5%`** |
| 25% Wi-Fi Burst Collision `JSR = +6 dB` | `76.8%` | **`99.2%`** |
| 25% Wi-Fi Burst Collision `JSR = +12 dB` | `2.8%` | **`96.5%`** |
| 25% Wi-Fi Burst Collision `JSR = +18 dB` | `0.0%` | **`95.2%`** |

---

## Architecture (`115.54 KB int8` Total Weights)

```text
8B payload + CRC-16 (80 bits)
  │
  ▼  Tail-Biting K=7 (0x79, 0x5B) Rate-1/2 Encoder (80 → 160 coded bits, zero tail overhead)
  ▼  TX_Net (54,130 params, 52.9 KB int8)
       • Global Orthogonal Spreading: Linear(160 → 320)  [spreads every bit across entire 320 µs]
       • Circular 1D-CNN Upsampler (160 → 320 → 640 complex @ 2.0 Msps) + Soft PAPR Limiter
       • Prepends 128-sample Up64+Down64 linear chirp sync (CFO-immune ±300 kHz)
       • 20× linear interpolation → 15,360 IQ10 words @ 40 Msps → RF SRAM 0x3fcd0000
  │
  ══ 2.4 GHz Over-the-Air Channel (ESP32-S3 PA → Air → ESP32-S3 LNA/ADC 16 Msps → /8 decimate) ══
  │
  ▼  Up64 + Down64 Matched Filter + 128-sample Coherent CFO Estimator (±0.12 kHz)
  ▼  Dual-Domain Anti-Jammer (parameter-free, differentiable during training)
       • Time-domain median-normalized soft burst blanker (crushes 25% Wi-Fi bursts)
       • 10 × 64-pt radix-2 FFT spectral soft-notch (excises +20 dB CW/BLE tones)
  ▼  RX_Net (59,906 params, 58.5 KB int8)
       • 1D-CNN Equalizer (640 → 160, 3 dilated depthwise-separable CircResBlocks)
       • Global Despreader: Linear(320 → 160 calibrated soft LLRs)
  ▼  2-Pass Wrap-Around Tail-Biting K=7 Soft Viterbi → 8B payload + CRC-16 check
```

**Why it beats classical LoRa under jamming:**
1. **Global time-frequency spreading** (`Linear 160 → 320`) ensures every coded bit is distributed across the entire `320 µs` body — a `25%` wideband Wi-Fi burst cannot wipe out any contiguous block of bits.
2. **Dual-domain anti-jammer** excises both narrowband tones (`64`-pt FFT soft-notch) and broadband impulses (time-domain soft blanker) *before* equalization, while the trained `TX_Net` learns waveforms that remain invertible after those notches.
3. **Calibrated soft LLRs + Tail-Biting `K=7` Soft Viterbi** extract ~5 dB of soft coding gain inside an exact `80`-bit frame with zero tail-bit overhead.

---

## Quick Start

### 1. Host C99 Self-Test (No Hardware Needed)

Verify the exact `int8` C99 `TX_Net → Channel (CFO + CW + Wi-Fi Burst) → RX_Net + Viterbi` pipeline on your laptop in ~1 second:

```bash
cc -O2 -Wall -Wextra -Isrc tools/host_selftest.c -lm -o /tmp/neurophy_selftest && /tmp/neurophy_selftest
```

### 2. Build & Flash ESP32-S3 (PlatformIO + ESP-IDF 5.4)

```bash
git clone https://github.com/offcats/esp32-neurophy.git
cd esp32-neurophy
pio run -t upload --upload-port /dev/cu.usbserial-XXXX
```

> Uses `RAM 30.7% (100.7 KB)` and `Flash 78.4% (822 KB)` on standard 8 MB ESP32-S3 boards. Static `.dram0.bss` stays strictly below `0x3fcd0000`, and inference scratch buffers are allocated once at boot (`np_alloc_scratch()`) outside the reserved 64 KiB RF SRAM aperture.

### 3. Serial CLI (`115200 8N1`)

| Command | Example | Description |
|---|---|---|
| `ntx <mhz> <dur_ms> <msg> [bo]` | `ntx 2479 5000 NEURO_OK 40` | Run `TX_Net` (`int8`) on-chip and loop 384 µs frame from `0x3fcd0000` |
| `nrx <mhz> <snaps> <gain>` | `nrx 2479 10 45` | Capture `1.024 ms` bursts @ `16 Msps`, run anti-jammer + `RX_Net` + Viterbi |
| `ltx <mhz> <dur_ms> <msg> [bo]` | `ltx 2479 5000 LORA_REF 40` | Equal-budget LoRa SF5 / BW 2.0 MHz transmitter baseline |
| `lrx <mhz> <snaps> <gain>` | `lrx 2479 10 45` | Equal-budget LoRa SF5 / BW 2.0 MHz receiver baseline |
| `dump <mhz> <gain>` | `dump 2479 45` | Dump `2,047` decimated `2.0 Msps` I/Q samples over UART |
| `reboot` | `reboot` | Clean software reset before switching a board from RX to virgin-boot TX |

### 4. Two-Board Over-the-Air Test (No SDR Required)

```bash
python3 tools/test_esp_to_esp.py \
  --port-a /dev/cu.usbserial-A5069RR4 \
  --port-b /dev/cu.usbserial-0001 \
  --freqs 2479 2472 \
  --mode neuro
```

### 5. Retrain from Scratch (PyTorch — ~28 s on Apple Silicon MPS / GPU)

```bash
python3 train/train_neurophy.py
```

Exports a fresh `src/neurophy_weights.h` (`int8` weights + per-layer scales) and `train/neurophy_ckpt.pt`, then runs the full `int8` vs LoRa SF5 benchmark.

---

## Honest Limitations & Regulatory Note

- **Burst-sized RF SRAM frames:** `0x3fcd0000` holds `15,360` TX IQ10 words (`384 µs` @ `40 Msps`) and `16,380` RX IQ10 words (`1,024 µs` @ `16 Msps`). This is built for short learned-PHY experiments and over-the-air research, not continuous multi-millisecond streaming.
- **CPU latency:** Unoptimized scalar C99 `RX_Net` runs in `~255 ms` per snapshot (`TX_Net` in `~220 ms`). Vectorizing the inner loops with ESP32-S3 PIE SIMD (`esp-dsp`) would drop this by `~8–10×`.
- **Virgin-boot TX bring-up:** Switching the same ESP32-S3 from RX promiscuous mode to RF-test TX requires a quick `reboot` (~1 s) so `esp_phy_rftest_init()` calibrates the PA cleanly.
- **RF compliance:** Transmit only in permitted bands and power levels for your jurisdiction (e.g., low-power bench testing in 2.4 GHz ISM `2400–2483.5 MHz`, or amateur 13 cm `2320–2450 MHz` with a valid license). Use `bo >= 40` for desk tests.

---

## Credits & Companion Projects

- **[offcats/esp32-bare-lora](https://github.com/offcats/esp32-bare-lora)** — Bare ESP32-S3 2.4 GHz LoRa CSS transceiver across `2325–2481 MHz` (zero LoRa silicon, zero SDR).
- **[offcats/esp32-neurolora](https://github.com/offcats/esp32-neurolora)** — `3.43 KB int8` 1D-CNN FEC & blind multi-frame soft combiner for stock Sub-GHz SX1262 LoRa.
- **[ESPARGOS/esp-sdr](https://github.com/ESPARGOS/esp-sdr)** & **[whstudio123/esp32-iq-tx](https://github.com/whstudio123/esp32-iq-tx)** — Foundational ESP32-S3 RF SRAM RX/TX register bring-up.

## License

GPL-3.0-or-later — see [LICENSE](LICENSE).

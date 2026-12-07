#!/usr/bin/env python3
"""
Two-board over-the-air link tester for esp32-neurophy (zero SDR, zero LoRa silicon).
Supports both NeuroPHY ('neuro') and the equal-budget LoRa SF5 baseline ('lora').
"""
import argparse
import threading
import time
import serial


def open_port(port: str, baud: int = 115200) -> serial.Serial:
    s = serial.Serial(port, baud, timeout=0.1)
    s.dtr = False
    s.rts = False
    time.sleep(0.15)
    s.reset_input_buffer()
    return s


def drain(s: serial.Serial, dur: float = 0.2) -> str:
    t0 = time.time()
    buf = bytearray()
    while time.time() - t0 < dur:
        n = s.in_waiting
        if n:
            buf.extend(s.read(n))
        else:
            time.sleep(0.01)
    return buf.decode("utf-8", errors="replace")


def send_cmd(s: serial.Serial, cmd: str) -> None:
    s.write((cmd + "\n").encode("ascii"))
    s.flush()


def reboot_and_wait(s: serial.Serial, label: str) -> None:
    send_cmd(s, "reboot")
    time.sleep(0.3)
    t0 = time.time()
    buf = ""
    while time.time() - t0 < 8.0:
        buf += drain(s, 0.15)
        if "READY" in buf:
            break
    for _ in range(5):
        send_cmd(s, "ping")
        if "PONG" in drain(s, 0.25):
            return
    raise RuntimeError(f"{label} did not respond after reboot")


def run_link(tx_port: serial.Serial, rx_port: serial.Serial, tx_name: str, rx_name: str,
             mhz: int, msg: str, mode: str, snaps: int, gain: int, bo: int) -> None:
    tx_cmd = "ntx" if mode == "neuro" else "ltx"
    rx_cmd = "nrx" if mode == "neuro" else "lrx"
    # Allow enough TX time for all on-chip RX snapshots (~260 ms/snap for NeuroPHY)
    tx_dur_ms = max(4500, snaps * (360 if mode == "neuro" else 160))

    print(f"\n>>> {tx_name} ({tx_cmd} {mhz} MHz bo={bo} msg='{msg}') ===> {rx_name} ({rx_cmd} {mhz} MHz snaps={snaps} gain={gain}) <<<")
    reboot_and_wait(tx_port, tx_name)

    tx_done = threading.Event()

    def tx_worker():
        send_cmd(tx_port, f"{tx_cmd} {mhz} {tx_dur_ms} {msg} {bo}")
        t0 = time.time()
        while time.time() - t0 < tx_dur_ms / 1000.0 + 3.0:
            out = drain(tx_port, 0.15)
            for line in out.splitlines():
                if any(k in line for k in ("NTX_", "LTX_")):
                    print(f"  [TX] {line}")
            if "TX_DONE" in out:
                break
        tx_done.set()

    th = threading.Thread(target=tx_worker, daemon=True)
    th.start()
    time.sleep(0.6)

    send_cmd(rx_port, f"{rx_cmd} {mhz} {snaps} {gain}")
    t0 = time.time()
    buf = ""
    while time.time() - t0 < tx_dur_ms / 1000.0 + 6.0:
        chunk = drain(rx_port, 0.15)
        if chunk:
            buf += chunk
            for line in chunk.splitlines():
                if any(k in line for k in ("NEUROPHY_RX_OK", "LORA_RX_OK", "NRX_DONE", "LRX_DONE", "NRX_DBG")):
                    print(f"  [RX] {line}")
            if "RX_DONE" in buf:
                break
    th.join(timeout=5.0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bidirectional bare ESP32-S3 OTA link test for esp32-neurophy")
    ap.add_argument("--port-a", required=True, help="Serial port for Node A")
    ap.add_argument("--port-b", required=True, help="Serial port for Node B")
    ap.add_argument("--freqs", nargs="+", type=int, default=[2479, 2472], help="Frequencies in MHz")
    ap.add_argument("--mode", choices=["neuro", "lora"], default="neuro", help="Protocol mode")
    ap.add_argument("--snaps", type=int, default=10, help="Number of RX snapshots")
    ap.add_argument("--gain", type=int, default=45, help="RX gain (0..80)")
    ap.add_argument("--bo", type=int, default=40, help="TX backoff in 0.25 dB steps")
    ap.add_argument("--msg", default="NEURO_OK", help="8-char ASCII payload")
    args = ap.parse_args()

    pa = open_port(args.port_a)
    pb = open_port(args.port_b)
    try:
        for mhz in args.freqs:
            run_link(pa, pb, "Node A", "Node B", mhz, args.msg[:8], args.mode, args.snaps, args.gain, args.bo)
            run_link(pb, pa, "Node B", "Node A", mhz, args.msg[:8], args.mode, args.snaps, args.gain, args.bo)
    finally:
        pa.close()
        pb.close()


if __name__ == "__main__":
    main()

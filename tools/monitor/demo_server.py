#!/usr/bin/env python3
"""Mock gfx900-server for testing tools/monitor/index.html and gfx900-top.py without a GPU."""

import argparse
import collections
import http.server
import json
import math
import os
import random
import socketserver
import threading
import time

START_MS = int(time.time() * 1000)
START_MONO = time.monotonic()
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.req_seq = 5
        self.series = collections.deque(maxlen=180)
        self.history = collections.deque(maxlen=200)
        self.active = self._idle_active()
        self.requests_total = 4
        self.requests_completed = 4
        self.requests_aborted = 0
        self.requests_errors = 0
        self.total_prompt_tokens = 12480
        self.total_completion_tokens = 896
        self.total_prefill_ms = 18900.0
        self.total_decode_ms = 15800.0
        self.peak_pp_tps = 684.2
        self.peak_decode_tps = 60.4
        self.mtp_cycles = 472
        self.mtp_drafted = 472
        self.mtp_accepted = 354
        self.mtp_emitted = 826
        self.cache_filled = 2480
        self.cache_slots = 3296
        self.decode_hits = 148200
        self.decode_misses = 6400
        self.prefill_hits = 412000
        self.prefill_misses = 51000
        self.cache_promos = 2480

        now_ms = int(time.time() * 1000)
        for i, (pt, ct, pp, dec, preview) in enumerate([
            (4096, 256, 684.2, 59.7, "Analyse architecture Vega 56 HBM2 bandwidth & cache MoE"),
            (198, 512, 207.3, 54.8, "Ecris un serveur HTTP asynchrone en C++20 avec epoll"),
            (8192, 128, 671.5, 60.4, "Resume ce diff de noyau hip_fast_kernels.hip"),
        ]):
            pp_ms = (pt / pp) * 1000.0
            dec_ms = (ct / dec) * 1000.0
            self.history.appendleft({
                "id": f"chatcmpl-{i}",
                "timestamp_ms": now_ms - (3 - i) * 45000,
                "status": "completed",
                "finish_reason": "stop",
                "stream": True,
                "prompt_preview": preview,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "max_tokens": 512,
                "decode_steps": int(ct / 1.72),
                "ttft_ms": pp_ms,
                "prefill_ms": pp_ms,
                "decode_ms": dec_ms,
                "total_ms": pp_ms + dec_ms,
                "pp_tps": pp,
                "decode_tps": dec,
                "spec_k": 1,
                "mtp_cycles": int(ct / 1.72),
                "mtp_drafted": int(ct / 1.72),
                "mtp_accepted": int(ct / 1.72 * 0.75),
                "mtp_emitted": ct,
                "mtp_accept_pct": 75.0,
                "mtp_tok_per_cycle": 1.75,
                "cache_decode_hit_pct": 95.8,
                "error": "",
            })

        for i in range(60):
            t = now_ms - (60 - i) * 1000
            self.series.append({
                "t_ms": t,
                "state": "decode" if 20 <= i <= 35 else "idle",
                "pp_tps": 640.0 if i == 19 else 0.0,
                "decode_tps": 56.0 + 3.5 * math.sin(i * 0.4) if 20 <= i <= 35 else 0.0,
                "gpu_busy_pct": 94.0 if 19 <= i <= 35 else 2.0,
                "vram_mib": 7420.0,
                "temp_c": 67.0 if 19 <= i <= 35 else 42.0,
                "power_w": 245.0 if 19 <= i <= 35 else 18.0,
                "cache_hit_pct": 95.8,
                "ram_gib": 14.6,
            })

    def _idle_active(self):
        return {
            "state": "idle", "id": "", "prompt_preview": "", "stream": False,
            "prompt_tokens": 0, "prefill_done_tokens": 0, "completion_tokens": 0,
            "max_tokens": 0, "decode_steps": 0, "elapsed_ms": 0.0, "prefill_ms": 0.0,
            "decode_ms": 0.0, "ttft_ms": 0.0, "live_pp_tps": 0.0, "live_decode_tps": 0.0,
            "request_decode_tps": 0.0, "spec_k": 1, "mtp_cycles": 0, "mtp_drafted": 0,
            "mtp_accepted": 0, "mtp_emitted": 0, "mtp_accept_pct": 0.0, "mtp_tok_per_cycle": 0.0,
        }

    def sample_tick(self):
        with self.lock:
            st = self.active["state"]
            busy = 96.0 if st != "idle" else 1.5
            pw = 252.0 if st != "idle" else 17.0
            temp = 68.0 if st != "idle" else 41.0
            self.series.append({
                "t_ms": int(time.time() * 1000),
                "state": st,
                "pp_tps": self.active["live_pp_tps"] if st == "prefill" else 0.0,
                "decode_tps": self.active["live_decode_tps"] if st == "decode" else 0.0,
                "gpu_busy_pct": busy,
                "vram_mib": 7450.0,
                "temp_c": temp,
                "power_w": pw,
                "cache_hit_pct": 100.0 * self.decode_hits / max(1, self.decode_hits + self.decode_misses),
                "ram_gib": 14.7,
            })

    def snapshot(self):
        with self.lock:
            up = time.monotonic() - START_MONO
            avg_pp = self.total_prompt_tokens / (self.total_prefill_ms / 1000.0) if self.total_prefill_ms else 0.0
            avg_dec = self.total_completion_tokens / (self.total_decode_ms / 1000.0) if self.total_decode_ms else 0.0
            act_s = (self.total_prefill_ms + self.total_decode_ms) / 1000.0
            return {
                "engine": {
                    "model_id": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
                    "backend": "hip-fast (mock)",
                    "host": "127.0.0.1",
                    "port": 18089,
                    "spec_k": 1,
                    "mtp_available": True,
                    "context_limit": 131072,
                    "resident_bytes": 3840 * 1024 * 1024,
                    "resident_tensors": 520,
                    "uptime_s": up,
                    "started_at_ms": START_MS,
                },
                "active": dict(self.active),
                "averages": {
                    "avg_pp_tps": avg_pp,
                    "avg_decode_tps": avg_dec,
                    "peak_pp_tps": self.peak_pp_tps,
                    "peak_decode_tps": self.peak_decode_tps,
                    "avg_ttft_ms": self.total_prefill_ms / max(1, self.requests_completed),
                    "p50_decode_tps": 57.2,
                    "p95_ttft_ms": 12100.0,
                    "duty_cycle_pct": min(100.0, 100.0 * act_s / max(1.0, up)),
                    "requests_total": self.requests_total,
                    "requests_completed": self.requests_completed,
                    "requests_aborted": self.requests_aborted,
                    "requests_errors": self.requests_errors,
                    "total_prompt_tokens": self.total_prompt_tokens,
                    "total_completion_tokens": self.total_completion_tokens,
                    "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                    "total_prefill_ms": self.total_prefill_ms,
                    "total_decode_ms": self.total_decode_ms,
                    "mtp": {
                        "cycles": self.mtp_cycles,
                        "drafted": self.mtp_drafted,
                        "accepted": self.mtp_accepted,
                        "emitted": self.mtp_emitted,
                        "accept_pct": 100.0 * self.mtp_accepted / max(1, self.mtp_drafted),
                        "tok_per_cycle": self.mtp_emitted / max(1, self.mtp_cycles),
                    },
                },
                "cache": {
                    "vram_alloc_bytes": 7450 * 1024 * 1024,
                    "arena_bytes": 11800 * 1024 * 1024,
                    "zero_copy": True,
                    "cache_slots": self.cache_slots,
                    "cache_filled": self.cache_filled,
                    "cache_slot_bytes": 1250000,
                    "cache_fill_pct": 100.0 * self.cache_filled / self.cache_slots,
                    "cache_promotions": self.cache_promos,
                    "decode_hits": self.decode_hits,
                    "decode_misses": self.decode_misses,
                    "decode_hit_pct": 100.0 * self.decode_hits / max(1, self.decode_hits + self.decode_misses),
                    "prefill_hits": self.prefill_hits,
                    "prefill_misses": self.prefill_misses,
                    "prefill_hit_pct": 100.0 * self.prefill_hits / max(1, self.prefill_hits + self.prefill_misses),
                    "mtp_present": True,
                    "mtp_cache_slots": 64,
                    "mtp_cache_filled": 64,
                    "mtp_cache_hits": 4200,
                    "mtp_cache_misses": 180,
                    "mtp_cache_hit_pct": 95.9,
                    "mtp_cache_promos": 82,
                },
                "hardware": {
                    "gpu": {
                        "available": True,
                        "card": "card0",
                        "vram_used_bytes": 7450 * 1024 * 1024,
                        "vram_total_bytes": 8176 * 1024 * 1024,
                        "busy_pct": 95.0 if self.active["state"] != "idle" else 2.0,
                        "temp_edge_c": 58.0 if self.active["state"] != "idle" else 39.0,
                        "temp_hotspot_c": 68.0 if self.active["state"] != "idle" else 42.0,
                        "power_w": 248.0 if self.active["state"] != "idle" else 17.0,
                        "power_cap_w": 333.0,
                        "sclk_mhz": 1590.0 if self.active["state"] != "idle" else 852.0,
                        "mclk_mhz": 800.0,
                        "fan_rpm": 2150,
                    },
                    "host": {
                        "process_rss_bytes": 14 * 1024 ** 3,
                        "ram_used_bytes": int(14.7 * 1024 ** 3),
                        "ram_total_bytes": 24 * 1024 ** 3,
                        "cgroup_limited": True,
                        "cpu_pct": 42.5 if self.active["state"] != "idle" else 1.8,
                        "load_1m": 1.15,
                    },
                },
                "series": list(self.series),
                "history": list(self.history),
            }

    def reset(self):
        with self.lock:
            self.requests_total = 0
            self.requests_completed = 0
            self.requests_aborted = 0
            self.requests_errors = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_prefill_ms = 0.0
            self.total_decode_ms = 0.0
            self.peak_pp_tps = 0.0
            self.peak_decode_tps = 0.0
            self.mtp_cycles = self.mtp_drafted = self.mtp_accepted = self.mtp_emitted = 0
            self.history.clear()
            self.series.clear()


STATE = MockState()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, body):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/monitor"):
            with open(HTML_PATH, "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
        elif path == "/health":
            self._send(200, "application/json", json.dumps({"status": "ok", "state": STATE.active["state"], "uptime_s": time.monotonic() - START_MONO}))
        elif path == "/api/metrics":
            self._send(200, "application/json", json.dumps(STATE.snapshot()))
        elif path == "/api/history":
            self._send(200, "application/json", json.dumps(list(STATE.history)))
        elif path == "/v1/models":
            self._send(200, "application/json", json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b-gsq-rco-iq3_xxs", "object": "model"}]}))
        else:
            self._send(404, "application/json", '{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if path == "/api/metrics/reset":
            STATE.reset()
            self._send(200, "application/json", '{"status":"ok"}')
            return
        if path == "/v1/chat/completions":
            req = json.loads(raw.decode("utf-8"))
            prompt = req.get("messages", [{}])[0].get("content", "test")
            max_toks = min(128, int(req.get("max_tokens", 32)))
            stream = bool(req.get("stream", False))
            with STATE.lock:
                rid = f"chatcmpl-{STATE.req_seq}"
                STATE.req_seq += 1
                STATE.requests_total += 1
                STATE.active = {
                    **STATE._idle_active(),
                    "state": "prefill",
                    "id": rid,
                    "prompt_preview": prompt[:120],
                    "stream": stream,
                    "prompt_tokens": 256,
                    "max_tokens": max_toks,
                }
            time.sleep(0.35)
            pp_tps = 650.0 + random.uniform(-20, 25)
            pp_ms = (256 / pp_tps) * 1000.0
            with STATE.lock:
                STATE.active["state"] = "decode"
                STATE.active["prefill_done_tokens"] = 256
                STATE.active["prefill_ms"] = pp_ms
                STATE.active["ttft_ms"] = pp_ms
                STATE.active["live_pp_tps"] = pp_tps
            words = ("La Vega 56 exploite 8 Gio de HBM2 avec un cache d'experts MoE en VRAM et un decodage speculatif MTP.").split()
            out_tokens = [words[i % len(words)] + " " for i in range(max_toks)]

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx, tok in enumerate(out_tokens):
                    time.sleep(0.017)
                    with STATE.lock:
                        STATE.active["completion_tokens"] = idx + 1
                        STATE.active["decode_steps"] = idx + 1
                        STATE.active["decode_ms"] += 17.0
                        STATE.active["live_decode_tps"] = 58.0 + random.uniform(-3, 3)
                    chunk = {"id": rid, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                time.sleep(0.017 * len(out_tokens))
                resp = {"id": rid, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out_tokens)}, "finish_reason": "length"}]}
                self._send(200, "application/json", json.dumps(resp))

            dec_ms = 17.0 * len(out_tokens)
            dec_tps = len(out_tokens) / (dec_ms / 1000.0)
            with STATE.lock:
                STATE.requests_completed += 1
                STATE.total_prompt_tokens += 256
                STATE.total_completion_tokens += len(out_tokens)
                STATE.total_prefill_ms += pp_ms
                STATE.total_decode_ms += dec_ms
                STATE.peak_pp_tps = max(STATE.peak_pp_tps, pp_tps)
                STATE.peak_decode_tps = max(STATE.peak_decode_tps, dec_tps)
                STATE.history.appendleft({
                    "id": rid, "timestamp_ms": int(time.time() * 1000), "status": "completed",
                    "finish_reason": "stop", "stream": stream, "prompt_preview": prompt[:120],
                    "prompt_tokens": 256, "completion_tokens": len(out_tokens), "max_tokens": max_toks,
                    "decode_steps": len(out_tokens), "ttft_ms": pp_ms, "prefill_ms": pp_ms,
                    "decode_ms": dec_ms, "total_ms": pp_ms + dec_ms, "pp_tps": pp_tps,
                    "decode_tps": dec_tps, "spec_k": 1, "mtp_cycles": len(out_tokens),
                    "mtp_drafted": len(out_tokens), "mtp_accepted": int(len(out_tokens) * 0.75),
                    "mtp_emitted": len(out_tokens), "mtp_accept_pct": 75.0,
                    "mtp_tok_per_cycle": 1.75, "cache_decode_hit_pct": 95.8, "error": "",
                })
                STATE.active = STATE._idle_active()
            return
        self._send(404, "application/json", '{"error":"not found"}')


class ReusableServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def ticker():
    while True:
        time.sleep(1.0)
        STATE.sample_tick()


def main():
    p = argparse.ArgumentParser(description="Mock gfx900-server for monitor UI testing")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    threading.Thread(target=ticker, daemon=True).start()
    srv = ReusableServer((args.host, args.port), Handler)
    print(f"Mock gfx900-monitor server listening on http://{args.host}:{args.port}/monitor", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

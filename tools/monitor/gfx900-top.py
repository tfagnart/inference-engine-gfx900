#!/usr/bin/env python3
"""Terminal live monitor (TUI + --once CLI snapshot) for gfx900-server."""

import argparse
import curses
import datetime
import json
import sys
import time
import urllib.error
import urllib.request

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def fetch_json(url, method="GET"):
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fmt_dur(sec):
    sec = int(sec or 0)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def fmt_time(ms):
    if not ms:
        return "-"
    return datetime.datetime.fromtimestamp(ms / 1000.0).strftime("%H:%M:%S")


def sparkline(values, width=28):
    vals = [max(0.0, float(v or 0.0)) for v in values[-width:]]
    if not vals:
        return ""
    mx = max(vals)
    if mx <= 0.0:
        return SPARK_CHARS[0] * len(vals)
    out = []
    for v in vals:
        idx = min(len(SPARK_CHARS) - 1, int((v / mx) * (len(SPARK_CHARS) - 1)))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def bar(pct, width=18):
    pct = max(0.0, min(100.0, float(pct or 0.0)))
    filled = int(round((pct / 100.0) * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {pct:5.1f}%"


def print_once(url, data):
    e = data.get("engine", {})
    a = data.get("active", {})
    av = data.get("averages", {})
    mtp = av.get("mtp", {})
    c = data.get("cache", {})
    hw = data.get("hardware", {})
    gpu = hw.get("gpu", {})
    host = hw.get("host", {})

    print(f"gfx900-top | {url} | model={e.get('model_id','-')} | backend={e.get('backend','-')} | uptime={fmt_dur(e.get('uptime_s'))}")
    print(f"State: {a.get('state','idle').upper()} | Live PP={a.get('live_pp_tps',0.0):.1f} t/s | Live Decode={a.get('live_decode_tps',0.0):.1f} t/s | TTFT={a.get('ttft_ms',0.0):.0f} ms")
    print(
        f"Session Avg: PP={av.get('avg_pp_tps',0.0):.1f} t/s (peak {av.get('peak_pp_tps',0.0):.1f}) | "
        f"Decode={av.get('avg_decode_tps',0.0):.1f} t/s (peak {av.get('peak_decode_tps',0.0):.1f}, P50 {av.get('p50_decode_tps',0.0):.1f}) | "
        f"TTFT={av.get('avg_ttft_ms',0.0):.0f} ms (P95 {av.get('p95_ttft_ms',0.0):.0f}) | Duty={av.get('duty_cycle_pct',0.0):.1f}%"
    )
    print(
        f"Totals: reqs={av.get('requests_completed',0)}/{av.get('requests_total',0)} (abort={av.get('requests_aborted',0)}, err={av.get('requests_errors',0)}) | "
        f"tokens={av.get('total_tokens',0)} (PP {av.get('total_prompt_tokens',0)} + Gen {av.get('total_completion_tokens',0)}) | "
        f"MTP={mtp.get('accept_pct',0.0):.1f}% ({mtp.get('tok_per_cycle',0.0):.2f} t/c)"
    )
    print(
        f"Cache: {c.get('cache_filled',0)}/{c.get('cache_slots',0)} slots ({c.get('cache_fill_pct',0.0):.1f}%) | "
        f"DecHit={c.get('decode_hit_pct',0.0):.1f}% | PrefillHit={c.get('prefill_hit_pct',0.0):.1f}% | Promos={c.get('cache_promotions',0)}"
    )
    if gpu.get("available") and gpu.get("vram_used_bytes") is not None:
        vram_u = gpu["vram_used_bytes"] / (1024 ** 3)
        vram_t = (gpu.get("vram_total_bytes") or (8 * 1024 ** 3)) / (1024 ** 3)
        print(
            f"GPU {gpu.get('card','')}: VRAM {vram_u:.2f}/{vram_t:.1f} GiB | Busy {gpu.get('busy_pct',0) or 0:.0f}% | "
            f"Temp {gpu.get('temp_hotspot_c') or gpu.get('temp_edge_c') or 0:.0f}C | "
            f"Power {gpu.get('power_w') or 0:.0f}/{gpu.get('power_cap_w') or 0:.0f}W | SCLK {gpu.get('sclk_mhz') or 0:.0f} MHz"
        )
    if host.get("ram_total_bytes"):
        ru = (host.get("ram_used_bytes") or 0) / (1024 ** 3)
        rt = host["ram_total_bytes"] / (1024 ** 3)
        print(f"Host RAM: {ru:.2f}/{rt:.1f} GiB{' (LXC)' if host.get('cgroup_limited') else ''} | CPU {host.get('cpu_pct') or 0:.1f}% | Load {host.get('load_1m') or 0:.2f}")
    hist = data.get("history", [])[:10]
    if hist:
        print("\nRecent requests:")
        for r in hist:
            print(
                f"  {fmt_time(r.get('timestamp_ms'))} {r.get('id','-'):<12} {r.get('status','-'):<9} "
                f"{r.get('prompt_tokens',0):>5}->{r.get('completion_tokens',0):<5} "
                f"PP={r.get('pp_tps',0.0):>6.1f} t/s  Dec={r.get('decode_tps',0.0):>5.1f} t/s  "
                f"TTFT={r.get('ttft_ms',0.0):>6.0f}ms  {r.get('prompt_preview','')[:50]}"
            )


def safe_add(win, y, x, text, attr=0):
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    clipped = text[: max(0, w - x - 1)]
    if clipped:
        try:
            win.addstr(y, x, clipped, attr)
        except curses.error:
            pass


def run_tui(stdscr, url, interval):
    curses.curs_set(0)
    stdscr.nodelay(True)
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_CYAN, -1)
    curses.init_pair(2, curses.COLOR_GREEN, -1)
    curses.init_pair(3, curses.COLOR_YELLOW, -1)
    curses.init_pair(4, curses.COLOR_RED, -1)
    curses.init_pair(5, curses.COLOR_MAGENTA, -1)
    curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)

    scroll = 0
    last_err = None
    data = None
    last_fetch = 0.0

    while True:
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            break
        elif ch in (curses.KEY_DOWN, ord("j")):
            scroll += 1
        elif ch in (curses.KEY_UP, ord("k")):
            scroll = max(0, scroll - 1)
        elif ch in (ord("r"), ord("R")):
            try:
                fetch_json(f"{url}/api/metrics/reset", method="POST")
                last_fetch = 0.0
            except Exception as ex:
                last_err = str(ex)

        now = time.monotonic()
        if now - last_fetch >= interval:
            last_fetch = now
            try:
                data = fetch_json(f"{url}/api/metrics")
                last_err = None
            except Exception as ex:
                last_err = str(ex)

        stdscr.erase()
        h, w = stdscr.getmaxyx()

        if data is None:
            safe_add(stdscr, 0, 0, f" gfx900-top | {url} | CONNECTING... ", curses.color_pair(6) | curses.A_BOLD)
            safe_add(stdscr, 2, 2, f"En attente du serveur ({last_err or '...'}) — 'q' pour quitter", curses.color_pair(3))
            stdscr.refresh()
            time.sleep(0.08)
            continue

        e = data.get("engine", {})
        a = data.get("active", {})
        av = data.get("averages", {})
        mtp = av.get("mtp", {})
        c = data.get("cache", {})
        hw = data.get("hardware", {})
        gpu = hw.get("gpu", {})
        host = hw.get("host", {})
        series = data.get("series", [])
        hist = data.get("history", [])

        status_txt = "OFFLINE" if last_err else "LIVE"
        header = f" gfx900-top | {e.get('model_id','-')} | {e.get('backend','-')} | spec={e.get('spec_k',0)} | up {fmt_dur(e.get('uptime_s'))} | {status_txt} "
        safe_add(stdscr, 0, 0, header.ljust(max(0, w - 1)), curses.color_pair(6 if not last_err else 4) | curses.A_BOLD)

        st = a.get("state", "idle")
        st_col = curses.color_pair(1 if st == "prefill" else (2 if st == "decode" else 3)) | curses.A_BOLD
        safe_add(stdscr, 2, 1, f"[{st.upper():^7}]", st_col)
        if st == "idle":
            safe_add(stdscr, 2, 12, "En attente d'une requete...")
        else:
            prog = (a.get("prefill_done_tokens", 0) / max(1, a.get("prompt_tokens", 1)) * 100.0) if st == "prefill" else (a.get("completion_tokens", 0) / max(1, a.get("max_tokens", 1)) * 100.0)
            safe_add(stdscr, 2, 12, f"{a.get('id','-')}  {bar(prog, 14)}  PP={a.get('live_pp_tps',0.0):.1f} t/s  Dec={a.get('live_decode_tps',0.0):.1f} t/s  {a.get('prompt_preview','')[:40]}")

        pp_spark = sparkline([p.get("pp_tps", 0.0) for p in series], 24)
        dec_spark = sparkline([p.get("decode_tps", 0.0) for p in series], 24)
        safe_add(stdscr, 4, 1, f"Prefill : live {a.get('live_pp_tps',0.0):6.1f} t/s | avg {av.get('avg_pp_tps',0.0):6.1f} | peak {av.get('peak_pp_tps',0.0):6.1f} | {pp_spark}", curses.color_pair(1))
        safe_add(stdscr, 5, 1, f"Decode  : live {a.get('live_decode_tps',0.0):6.1f} t/s | avg {av.get('avg_decode_tps',0.0):6.1f} | peak {av.get('peak_decode_tps',0.0):6.1f} | P50 {av.get('p50_decode_tps',0.0):5.1f} | {dec_spark}", curses.color_pair(2))
        safe_add(stdscr, 6, 1, f"Session : reqs={av.get('requests_completed',0)}/{av.get('requests_total',0)} (ab={av.get('requests_aborted',0)}, err={av.get('requests_errors',0)}) | toks={av.get('total_tokens',0)} | TTFT={av.get('avg_ttft_ms',0.0):.0f}ms (P95 {av.get('p95_ttft_ms',0.0):.0f}ms) | Duty={av.get('duty_cycle_pct',0.0):.1f}%")
        safe_add(stdscr, 7, 1, f"MTP/Cache: MTP {mtp.get('accept_pct',0.0):.1f}% ({mtp.get('tok_per_cycle',0.0):.2f} t/c) | Slots {c.get('cache_filled',0)}/{c.get('cache_slots',0)} ({c.get('cache_fill_pct',0.0):.0f}%) | DecHit {c.get('decode_hit_pct',0.0):.1f}% | Promos {c.get('cache_promotions',0)}", curses.color_pair(5))

        if gpu.get("available") and gpu.get("vram_used_bytes") is not None:
            vu = gpu["vram_used_bytes"] / (1024 ** 3)
            vt = (gpu.get("vram_total_bytes") or (8 * 1024 ** 3)) / (1024 ** 3)
            gpu_str = f"Vega56  : VRAM {vu:.2f}/{vt:.1f} GiB | Busy {gpu.get('busy_pct') or 0:.0f}% | Temp {gpu.get('temp_hotspot_c') or gpu.get('temp_edge_c') or 0:.0f}C | {gpu.get('power_w') or 0:.0f}/{gpu.get('power_cap_w') or 0:.0f}W | {gpu.get('sclk_mhz') or 0:.0f}MHz"
        else:
            gpu_str = f"VRAM    : alloc {c.get('vram_alloc_bytes',0)/(1024**3):.2f} GiB (sysfs N/A)"
        ram_u = (host.get("ram_used_bytes") or 0) / (1024 ** 3)
        ram_t = (host.get("ram_total_bytes") or 0) / (1024 ** 3)
        safe_add(stdscr, 8, 1, f"{gpu_str} | RAM {ram_u:.1f}/{ram_t:.1f}G | CPU {host.get('cpu_pct') or 0:.1f}%", curses.color_pair(3))

        safe_add(stdscr, 10, 1, f"{'TIME':<9} {'ID':<11} {'STATUS':<9} {'TOKS':<12} {'TTFT':>7} {'PP t/s':>8} {'DEC t/s':>8} {'MTP':>7} {'HIT%':>6}  PROMPT", curses.A_BOLD | curses.A_UNDERLINE)
        max_rows = max(1, h - 13)
        scroll = min(scroll, max(0, len(hist) - max_rows))
        for idx, r in enumerate(hist[scroll : scroll + max_rows]):
            y = 11 + idx
            st_r = r.get("status", "-")
            col = curses.color_pair(2 if st_r == "completed" else (3 if st_r == "aborted" else 4))
            toks = f"{r.get('prompt_tokens',0)}->{r.get('completion_tokens',0)}"
            hit = f"{r['cache_decode_hit_pct']:.0f}%" if r.get("cache_decode_hit_pct") is not None else "-"
            mtp_s = f"{r.get('mtp_accept_pct',0):.0f}%" if r.get("spec_k", 0) > 0 else "-"
            line = (
                f"{fmt_time(r.get('timestamp_ms')):<9} {r.get('id','-'):<11} {st_r:<9} {toks:<12} "
                f"{r.get('ttft_ms',0.0):>6.0f}m {r.get('pp_tps',0.0):>8.1f} {r.get('decode_tps',0.0):>8.1f} "
                f"{mtp_s:>7} {hit:>6}  {r.get('prompt_preview','')}"
            )
            safe_add(stdscr, y, 1, line, col if st_r != "completed" else 0)

        safe_add(stdscr, h - 1, 1, " [j/k ou fleches] defiler  [r] reset stats  [q] quitter ", curses.A_DIM)
        stdscr.refresh()
        time.sleep(0.08)


def main():
    parser = argparse.ArgumentParser(description="Live CLI/TUI monitor for gfx900-server")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Server base URL")
    parser.add_argument("--interval", type=float, default=0.5, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    if args.once:
        try:
            data = fetch_json(f"{url}/api/metrics")
        except Exception as ex:
            print(f"Error fetching {url}/api/metrics: {ex}", file=sys.stderr)
            return 1
        print_once(url, data)
        return 0

    try:
        curses.wrapper(run_tui, url, max(0.1, args.interval))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

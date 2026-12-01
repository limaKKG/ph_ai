import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

from runtime import configure


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-gb", type=float, default=3)
    parser.add_argument("--cpu-percent", type=float, default=180)
    parser.add_argument("--timeout-min", type=float, default=120)
    parser.add_argument("--stats", type=Path, default=Path("artifacts/resources.json"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("Укажите команду после --")
    if min(args.memory_gb, args.cpu_percent, args.timeout_min) <= 0:
        parser.error("Ограничения должны быть положительными")
    configure()
    started = time.monotonic()
    initial_swap = psutil.swap_memory().used
    child = subprocess.Popen(command, start_new_session=True)
    try:
        process = psutil.Process(child.pid)
        process.nice(10)
    except psutil.NoSuchProcess:
        child.wait()
    peak_rss = 0
    peak_cpu = 0
    reason = None
    previous_cpu = 0
    previous_time = started
    samples = []
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        while child.poll() is None:
            time.sleep(0.5)
            if child.poll() is not None:
                break
            try:
                processes = [process] + process.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            rss = 0
            cpu_time = 0
            for item in processes:
                try:
                    rss += item.memory_info().rss
                    times = item.cpu_times()
                    cpu_time += times.user + times.system
                except psutil.NoSuchProcess:
                    pass
            now = time.monotonic()
            cpu = max(0, cpu_time - previous_cpu) / (now - previous_time) * 100
            peak_rss = max(peak_rss, rss)
            peak_cpu = max(peak_cpu, cpu)
            memory = psutil.virtual_memory()
            swap_growth = max(0, psutil.swap_memory().used - initial_swap)
            if len(samples) == 0 or now - started - samples[-1]["seconds"] >= 10:
                samples.append({"seconds": round(now - started, 2), "rss_bytes": rss, "cpu_percent": round(cpu, 1), "available_bytes": memory.available, "swap_growth_bytes": swap_growth})
            if rss > args.memory_gb * 1024**3:
                reason = "memory_limit"
            elif memory.available < 1.5 * 1024**3:
                reason = "system_memory_low"
            elif swap_growth > 1024**3:
                reason = "swap_growth"
            elif now - started > args.timeout_min * 60:
                reason = "time_limit"
            if reason:
                break
            if cpu > args.cpu_percent:
                pause = min(3, (cpu / args.cpu_percent - 1) * (now - previous_time))
                try:
                    os.killpg(child.pid, signal.SIGSTOP)
                except ProcessLookupError:
                    break
                time.sleep(pause)
                try:
                    os.killpg(child.pid, signal.SIGCONT)
                except ProcessLookupError:
                    break
            previous_time = now
            previous_cpu = cpu_time
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGCONT)
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        summary = {"command": command, "elapsed_seconds": time.monotonic() - started, "returncode": child.returncode, "stop_reason": reason, "peak_rss_bytes": peak_rss, "peak_sample_cpu_percent": peak_cpu, "limits": {"memory_gb": args.memory_gb, "cpu_percent": args.cpu_percent, "timeout_min": args.timeout_min}, "samples": samples}
        args.stats.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "samples"}), flush=True)
    return 125 if reason else child.returncode


if __name__ == "__main__":
    sys.exit(main())

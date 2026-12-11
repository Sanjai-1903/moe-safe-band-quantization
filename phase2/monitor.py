"""
monitor.py — live CPU / RAM / GPU usage, side by side, refreshed every second.

Usage:
  python monitor.py                 # whole container + GPU
  python monitor.py --match qwen    # also show processes whose command contains "qwen"
"""

import argparse
import os
import time

import psutil
import pynvml


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_memory():
    """Container RAM limit and usage (cgroup v2), falling back to the host."""
    limit, usage = read("/sys/fs/cgroup/memory.max"), read("/sys/fs/cgroup/memory.current")
    if limit and usage and limit != "max":
        return int(usage), int(limit)
    vm = psutil.virtual_memory()
    return vm.total - vm.available, vm.total


def bar(frac, width=20):
    frac = max(0.0, min(1.0, frac))
    n = int(frac * width)
    return "[" + "#" * n + "." * (width - n) + "]"


def gb(b):
    return b / 1024**3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="qwen", help="Show processes whose command line contains this")
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()

    pynvml.nvmlInit()
    gpus = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    cpu_limit = os.cpu_count()
    quota = read("/sys/fs/cgroup/cpu.max")
    if quota and not quota.startswith("max"):
        q, p = quota.split()
        cpu_limit = int(q) / int(p)
    psutil.cpu_percent()  # prime the counter

    while True:
        time.sleep(args.interval)
        # Left column: CPU and RAM
        cpu_pct = psutil.cpu_percent()
        cores_busy = cpu_pct / 100 * os.cpu_count()
        used, limit = cgroup_memory()
        left = [
            "CPU / RAM",
            f"CPU  {bar(cores_busy / cpu_limit)} {cores_busy:5.1f}/{cpu_limit:.0f} cores",
            f"RAM  {bar(used / limit)} {gb(used):6.1f}/{gb(limit):.0f} GB",
        ]
        # Right column: GPU
        right = ["GPU"]
        for i, h in enumerate(gpus):
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            right.append(f"GPU{i} util {bar(util / 100)} {util:3d}%")
            right.append(f"GPU{i} mem  {bar(mem.used / mem.total)} {gb(mem.used):5.1f}/{gb(mem.total):.0f} GB")

        # Processes matching --match: their own CPU, RAM and GPU memory
        gpu_mem = {}
        for h in gpus:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                gpu_mem[p.pid] = gpu_mem.get(p.pid, 0) + (p.usedGpuMemory or 0)
        procs = []
        for p in psutil.process_iter(["pid", "cmdline", "memory_info"]):
            cmd = " ".join(p.info["cmdline"] or [])
            if args.match and args.match in cmd and "monitor.py" not in cmd:
                try:
                    procs.append((p.info["pid"], p.cpu_percent(interval=None),
                                  p.info["memory_info"].rss, gpu_mem.get(p.info["pid"], 0), cmd))
                except psutil.Error:
                    pass

        os.system("clear")
        print(time.strftime("%H:%M:%S"))
        for i in range(max(len(left), len(right))):
            l = left[i] if i < len(left) else ""
            r = right[i] if i < len(right) else ""
            print(f"{l:<50}  |  {r}")
        print()
        if procs:
            print(f"Processes matching '{args.match}':")
            print(f"  {'PID':>7} {'CPU%':>7} {'RAM GB':>8} {'GPU GB':>8}  COMMAND")
            for pid, cpu, rss, g, cmd in procs:
                print(f"  {pid:>7} {cpu:>7.0f} {gb(rss):>8.1f} {gb(g):>8.1f}  {cmd[:60]}")
        else:
            print(f"No process matching '{args.match}'")
        print("\nCtrl+C to quit")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

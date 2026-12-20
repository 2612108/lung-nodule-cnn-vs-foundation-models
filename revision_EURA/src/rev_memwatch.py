"""Small in-process RAM watchdog for the bài 1 revision jobs (the paper15 mem_guard only acts on ~/paper15 jobs).
A daemon thread reads /proc/meminfo every 3 s; if MemAvailable stays below LIMIT_GB for two readings in a row the
process exits with code 3 (only this process, nothing else is touched). Import and call start() at the top of a job."""
import os, sys, time, threading

LIMIT_GB = float(os.environ.get("REV_MEM_LIMIT_GB", "3.0"))


def avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) / 2**20
    return 99.0


def _loop():
    bad = 0
    while True:
        a = avail_gb(); bad = bad + 1 if a < LIMIT_GB else 0
        if bad >= 2:
            print(f"rev_memwatch: MemAvailable {a:.1f} GB < {LIMIT_GB} GB, exiting to protect the machine", file=sys.stderr, flush=True)
            os._exit(3)
        time.sleep(3)


def start():
    threading.Thread(target=_loop, daemon=True).start()

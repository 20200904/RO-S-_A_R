"""CPU timings for the final report are measured with no other jobs running."""
from __future__ import annotations

import os
import time


def require_quiet(max_load: float = 1.0, wait_s: float = 600.0) -> dict:
    """(The 1-minute load average decays with a 1-minute time constant, so after a heavy job it
    takes a few minutes to fall to max_load.) Wait up to wait_s for the 1-minute load average to fall to max_load or below; refuse to time
    otherwise. Returns what was observed, for the results JSON."""
    t0 = time.time()
    while os.getloadavg()[0] > max_load and time.time() - t0 < wait_s:
        time.sleep(5)
    load = os.getloadavg()
    if load[0] > max_load:
        raise SystemExit(f"CPU busy (1-min load {load[0]:.2f} > {max_load}): stop other jobs before the final timing")
    return {"loadavg_1_5_15_before_timing": list(load), "cpu_count": os.cpu_count(),
            "measured": time.strftime("%Y-%m-%d %H:%M:%S")}

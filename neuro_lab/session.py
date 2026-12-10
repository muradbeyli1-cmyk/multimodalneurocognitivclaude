"""Sessiya yaddaşı: bütün sınaqlar (trials), biometrik zaman xətti və statistikalar."""
from __future__ import annotations

import statistics
import threading
import time
from datetime import datetime


class Session:
    def __init__(self) -> None:
        self.start_dt = datetime.now()
        self.t0 = time.time()
        self.end_dt: datetime | None = None
        self.records: list[dict] = []
        self.timeline: list[dict] = []
        self.task_runs: list[dict] = []
        self.snapshot_fn = lambda: {}
        self.ble_used = False
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- yazma
    def add_trial(self, task: str, trial: int, stimulus: str, response: str,
                  correct: bool, rt_ms, extra: str = "") -> None:
        snap = {}
        try:
            snap = self.snapshot_fn() or {}
        except Exception:
            pass
        row = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "t_s": round(time.time() - self.t0, 2),
            "task": task,
            "trial": trial,
            "stimulus": stimulus,
            "response": response,
            "correct": 1 if correct else 0,
            "rt_ms": None if rt_ms is None else round(float(rt_ms), 1),
            "cli": snap.get("cli"),
            "hr": snap.get("hr"),
            "extra": extra,
        }
        with self._lock:
            self.records.append(row)

    def add_timeline(self, row: dict) -> None:
        with self._lock:
            self.timeline.append(row)

    def log_task_run(self, name: str, completed: bool) -> None:
        self.task_runs.append({"task": name, "completed": completed,
                               "t_s": round(time.time() - self.t0, 1)})

    def finish(self) -> None:
        self.end_dt = datetime.now()

    # --------------------------------------------------------------- oxuma
    def task_names(self) -> list[str]:
        seen: list[str] = []
        for r in self.records:
            if r["task"] not in seen:
                seen.append(r["task"])
        return seen

    def stats(self, task: str | None = None) -> dict:
        with self._lock:
            rows = [r for r in self.records if task is None or r["task"] == task]
        n = len(rows)
        errors = sum(1 for r in rows if not r["correct"])
        rts = [r["rt_ms"] for r in rows if r["rt_ms"] is not None and r["correct"]]
        return {
            "task": task or "ÜMUMİ",
            "n": n,
            "errors": errors,
            "error_pct": round(100.0 * errors / n, 1) if n else 0.0,
            "mean_rt": round(statistics.fmean(rts), 1) if rts else None,
            "median_rt": round(statistics.median(rts), 1) if rts else None,
            "sd_rt": round(statistics.pstdev(rts), 1) if len(rts) > 1 else None,
            "min_rt": round(min(rts), 1) if rts else None,
            "max_rt": round(max(rts), 1) if rts else None,
        }

    def recent_performance(self, n: int = 8):
        """Son n sınaq üzrə səhv nisbəti və RT yavaşlaması (koqnitiv yük üçün)."""
        with self._lock:
            rows = list(self.records)
        if len(rows) < 3:
            return None
        recent = rows[-n:]
        err_rate = sum(1 for r in recent if not r["correct"]) / len(recent)
        rt_ratio = None
        rts = [r["rt_ms"] for r in recent if r["rt_ms"] is not None and r["correct"]]
        if rts:
            same = [r["rt_ms"] for r in rows
                    if r["task"] == recent[-1]["task"] and r["rt_ms"] is not None and r["correct"]]
            if len(same) >= 6:
                ref = statistics.median(same)
                if ref > 0:
                    rt_ratio = statistics.fmean(rts) / ref
        return {"err_rate": err_rate, "rt_ratio": rt_ratio}

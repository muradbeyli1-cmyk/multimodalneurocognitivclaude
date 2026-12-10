"""Sessiya bitəndə bütün statistikaları session_report.csv faylına yazır."""
from __future__ import annotations

import csv
import statistics

TIMELINE_COLS = ["t_s", "face_found", "cli", "hr", "hr_source", "blink_rate", "blink_count",
                 "ear", "mar", "yawns", "roll", "pitch", "yaw", "alpha", "beta", "theta"]
TRIAL_COLS = ["timestamp", "t_s", "task", "trial", "stimulus", "response", "correct",
              "rt_ms", "cli", "hr", "extra"]


def _avg(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.fmean(vals), 2) if vals else ""


def write_report(session, path: str, baseline: dict, ble_info: str = "") -> str:
    session.finish()
    tl = session.timeline
    duration = round((session.end_dt - session.start_dt).total_seconds(), 1)
    overall = session.stats(None)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)

        w.writerow(["[SESSİYA XÜLASƏSİ]"])
        w.writerow(["göstərici", "dəyər"])
        w.writerow(["başlama", session.start_dt.isoformat(timespec="seconds")])
        w.writerow(["bitmə", session.end_dt.isoformat(timespec="seconds")])
        w.writerow(["müddət_san", duration])
        w.writerow(["ümumi_sınaq_sayı", overall["n"]])
        w.writerow(["ümumi_səhv_faizi", overall["error_pct"]])
        w.writerow(["orta_RT_ms", overall["mean_rt"] if overall["mean_rt"] is not None else ""])
        w.writerow(["orta_koqnitiv_yük", _avg([r.get("cli") for r in tl])])
        w.writerow(["maks_koqnitiv_yük", max([r["cli"] for r in tl if r.get("cli") is not None], default="")])
        w.writerow(["orta_nəbz", _avg([r.get("hr") for r in tl])])
        w.writerow(["orta_göz_qırpma_per_dəq", _avg([r.get("blink_rate") for r in tl])])
        w.writerow(["əsnəmə_sayı", tl[-1]["yawns"] if tl else 0])
        w.writerow(["göz_qırpma_sayı", tl[-1]["blink_count"] if tl else 0])
        w.writerow(["BLE_saat", ble_info or "istifadə edilmədi"])
        for k, v in (baseline or {}).items():
            w.writerow([f"kalibrləmə_{k}", v])
        w.writerow([])

        w.writerow(["[TAPŞIRIQ ÜZRƏ STATİSTİKA]"])
        w.writerow(["tapşırıq", "sınaq_sayı", "səhv_sayı", "səhv_faizi", "orta_RT_ms",
                    "median_RT_ms", "std_RT_ms", "min_RT_ms", "maks_RT_ms"])
        for name in session.task_names():
            s = session.stats(name)
            w.writerow([name, s["n"], s["errors"], s["error_pct"], s["mean_rt"], s["median_rt"],
                        s["sd_rt"], s["min_rt"], s["max_rt"]])
        w.writerow([])

        w.writerow(["[TAPŞIRIQ BURAXILIŞLARI]"])
        w.writerow(["tapşırıq", "tam_bitdi", "t_san"])
        for r in session.task_runs:
            w.writerow([r["task"], int(r["completed"]), r["t_s"]])
        w.writerow([])

        w.writerow(["[BÜTÜN SINAQLAR]"])
        w.writerow(TRIAL_COLS)
        for r in session.records:
            w.writerow([r.get(c, "") for c in TRIAL_COLS])
        w.writerow([])

        w.writerow(["[BİOMETRİK ZAMAN XƏTTİ (1 Hz)]"])
        w.writerow(TIMELINE_COLS)
        for r in tl:
            w.writerow([r.get(c, "") for c in TIMELINE_COLS])
    return path

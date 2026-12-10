"""
Koqnitiv Yük İndeksi (0-100) və simulyasiya edilmiş EEG dalğaları (Alfa/Beta/Teta).

DİQQƏT: Bu, tibbi ölçmə DEYİL. İndeks kamera/nəbz/performans göstəricilərindən
hesablanan evristik qiymətdir; EEG dalğaları isə bu indeksə uyğun SİMULYASİYA edilir.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


class CognitiveLoadEngine:
    """Çəkili evristik model. Mövcud olmayan komponentlər çəkidən çıxarılır."""

    WEIGHTS = {
        "pulse": 0.22,     # nəbzin bazadan yüksəlməsi
        "blink": 0.14,     # göz qırpma tezliyinin bazadan sapması
        "yawn": 0.10,      # əsnəmə (yorğunluq)
        "head": 0.08,      # başın əyilməsi / sürüşməsi
        "perf_err": 0.24,  # son tapşırıqlarda səhv faizi
        "perf_rt": 0.22,   # reaksiya müddətinin yavaşlaması
    }

    def __init__(self) -> None:
        self.cli = 25.0
        self.components: dict[str, float] = {}
        self.history: deque = deque(maxlen=240)   # (t, cli)

    def update(self, bio, baseline: dict, hr, perf) -> float:
        base_hr = baseline.get("bpm") or 70.0
        base_blink = baseline.get("blink_rate") or 15.0
        base_roll = baseline.get("roll", 0.0)

        terms: dict[str, float] = {}
        if bio.face_found or bio.camera_ok:
            terms["blink"] = _clip01(abs(bio.blink_rate - base_blink) / 12.0)
            terms["yawn"] = _clip01(bio.recent_yawns / 3.0)
            terms["head"] = _clip01(abs(bio.roll - base_roll) / 25.0)
        if hr:
            terms["pulse"] = _clip01((hr - base_hr) / 30.0)
        if perf:
            terms["perf_err"] = _clip01(perf["err_rate"] / 0.5)
            if perf.get("rt_ratio") is not None:
                terms["perf_rt"] = _clip01((perf["rt_ratio"] - 1.0) / 0.5)

        if terms:
            wsum = sum(self.WEIGHTS[k] for k in terms)
            raw = 100.0 * sum(self.WEIGHTS[k] * v for k, v in terms.items()) / wsum
            # tapşırıq yoxdursa baza səviyyəsi 15-dən başlasın
            raw = 15.0 + raw * 0.85
        else:
            raw = 20.0
        self.components = terms
        self.cli += (raw - self.cli) * 0.25          # EMA hamarlaşdırma
        self.cli = float(max(0.0, min(100.0, self.cli)))
        return self.cli


class EEGSimulator:
    """Koqnitiv yükə uyğun Teta (4-7 Hz), Alfa (8-12 Hz), Beta (13-30 Hz) simulyasiyası.

    Yük artdıqca: Teta ↑ (frontal-midline theta), Beta ↑, Alfa ↓ (alfa-blokada).
    """
    FS = 128
    SECONDS = 5
    BASE = {"Teta": 6.0, "Alfa": 10.0, "Beta": 20.0}

    def __init__(self) -> None:
        n = self.FS * self.SECONDS
        self.buf = {b: deque([0.0] * n, maxlen=n) for b in self.BASE}
        self.phase = {b: float(np.random.uniform(0, 2 * math.pi)) for b in self.BASE}
        self.freq = dict(self.BASE)
        self.amp = {"Teta": 0.4, "Alfa": 1.0, "Beta": 0.3}
        self.t = 0.0
        self.x = np.linspace(-self.SECONDS, 0, n)

    def step(self, dt: float, cli: float) -> None:
        L = max(0.0, min(1.0, cli / 100.0))
        target = {"Teta": 0.35 + 0.65 * L, "Alfa": 1.15 - 0.85 * L, "Beta": 0.25 + 0.95 * L}
        n = max(1, int(round(dt * self.FS)))
        k = np.arange(1, n + 1)
        env = 1.0 + 0.25 * math.sin(2 * math.pi * 0.17 * self.t)
        for b, base in self.BASE.items():
            self.amp[b] += (target[b] - self.amp[b]) * 0.08
            self.freq[b] += (base - self.freq[b]) * 0.02 + np.random.normal(0, 0.04)
            ph = self.phase[b] + 2 * math.pi * self.freq[b] * k / self.FS
            sig = self.amp[b] * env * (0.75 * np.sin(ph) + 0.25 * np.sin(1.37 * ph + 1.0))
            sig = sig + np.random.normal(0, 0.10, n)
            self.phase[b] = float(ph[-1] % (2 * math.pi))
            self.buf[b].extend(sig.tolist())
        self.t += dt

    def power(self) -> dict:
        return {b: round(a * a, 3) for b, a in self.amp.items()}

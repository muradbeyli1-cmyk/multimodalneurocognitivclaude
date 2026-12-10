"""
Real-vaxt audio sintezatoru (numpy + sounddevice).

Heç bir xarici səs faylı istifadə edilmir - bütün səslər 'callback' daxilində
ədədi olaraq generasiya olunur:

  * Binaural Beats : sol qulağa  f_c - beat/2 , sağ qulağa f_c + beat/2  (Hz)
  * Brown Noise    : hər kanal üçün MÜSTƏQİL ağ küyün sızan inteqralı (-6 dB/oktava)
  * Oddball tonları: 440 Hz (standart) / 880 Hz (fərqli) - qısa, yumşaq başlanğıclı ton

Kanalların qarışmaması (Oddball testi zamanı):
  - Sol və sağ kanal tamamilə ayrı massivlərdə hesablanır, aralarında heç bir
    'cross-feed' və ya mono-downmix yoxdur.
  - Oddball tonu hər iki kanala EYNİ amplitud və fazada verilir (diotik), binaural
    daşıyıcılar (100-400 Hz) isə ton tezliklərindən (440/880) uzaq saxlanılır.
  - Test aktiv olanda fon səs (beats + noise) yumşaq şəkildə ~25%-ə endirilir ('ducking'),
    beləliklə ton həmişə aydın eşidilir, lakin binaural fərq pozulmur.
"""
from __future__ import annotations

import threading
import time

import numpy as np

try:
    import sounddevice as sd
    _SD_ERR = ""
except Exception as exc:  # PortAudio yoxdursa və ya modul quraşdırılmayıbsa
    sd = None
    _SD_ERR = str(exc)

TWO_PI = 2.0 * np.pi


class AudioEngine:
    SR = 44100
    BLOCK = 512

    def __init__(self) -> None:
        self.available = False
        self.error = ""
        self._stream = None
        self._lock = threading.Lock()

        # --- idarə parametrləri ---
        self.bg_enabled = True
        self.master = 0.5          # 0..1
        self.beat_vol = 0.45       # 0..1
        self.noise_vol = 0.30      # 0..1
        self.carrier = 200.0       # Hz
        self.beat_target = 10.0    # Hz
        self.oddball_mode = False

        # --- daxili vəziyyət ---
        self._beat_cur = 10.0
        self._carrier_cur = 200.0
        self._ph_l = 0.0
        self._ph_r = 0.0
        self._brown_l = 0.0
        self._brown_r = 0.0
        self._duck = 1.0
        self._gain = 0.0           # fade-in
        self._rng = np.random.default_rng()
        self._tone = None          # dict: freq, total, pos
        self._onset_perf = None    # tonun real başlama anı (perf_counter)
        self.last_level = 0.0

    # ------------------------------------------------------------------ API
    def start(self) -> bool:
        if sd is None:
            self.error = f"sounddevice yoxdur: {_SD_ERR}"
            return False
        try:
            self._stream = sd.OutputStream(
                samplerate=self.SR, channels=2, dtype="float32",
                blocksize=self.BLOCK, latency="low", callback=self._callback,
            )
            self._stream.start()
            self.available = True
            self.error = ""
        except Exception as exc:
            self.available = False
            self.error = f"Audio cihaz açılmadı: {exc}"
        return self.available

    def stop(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass
        self._stream = None
        self.available = False

    def set_params(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            self.carrier = float(np.clip(self.carrier, 100.0, 400.0))
            self.beat_target = float(np.clip(self.beat_target, 0.5, 40.0))

    def set_oddball_mode(self, on: bool) -> None:
        with self._lock:
            self.oddball_mode = bool(on)

    def play_tone(self, freq: float, dur: float = 0.12) -> bool:
        """Qısa ton növbəyə qoyulur. Qaytarır: audio mövcuddursa True."""
        if not self.available:
            return False
        with self._lock:
            self._tone = {"freq": float(freq), "total": int(dur * self.SR), "pos": 0}
            self._onset_perf = None
        return True

    def consume_onset(self):
        """Ton həqiqətən çalınmağa başlayanda perf_counter anını qaytarır (bir dəfə)."""
        with self._lock:
            t = self._onset_perf
            self._onset_perf = None
        return t

    # ------------------------------------------------------------- callback
    def _callback(self, outdata, frames, time_info, status):  # noqa: ARG002
        t0 = time.perf_counter()
        try:
            latency = float(time_info.outputBufferDacTime - time_info.currentTime)
            if not (0.0 <= latency < 1.0):
                latency = 0.0
        except Exception:
            latency = 0.0

        with self._lock:
            bg = self.bg_enabled
            master = self.master
            beat_vol = self.beat_vol
            noise_vol = self.noise_vol
            carrier_t = self.carrier
            beat_t = self.beat_target
            odd = self.oddball_mode
            tone = self._tone

        sr = self.SR
        n = np.arange(frames, dtype=np.float64)

        # --- yumşaq keçidlər (kliksiz) ---
        self._beat_cur += (beat_t - self._beat_cur) * 0.02
        self._carrier_cur += (carrier_t - self._carrier_cur) * 0.02
        duck_target = 0.25 if odd else 1.0
        self._duck += (duck_target - self._duck) * 0.05
        gain_target = 1.0 if bg else 0.0
        self._gain += (gain_target - self._gain) * 0.03

        # --- Binaural beats (hər kanal ayrıca) ---
        f_l = self._carrier_cur - self._beat_cur / 2.0
        f_r = self._carrier_cur + self._beat_cur / 2.0
        ph_l = self._ph_l + TWO_PI * f_l * n / sr
        ph_r = self._ph_r + TWO_PI * f_r * n / sr
        self._ph_l = (self._ph_l + TWO_PI * f_l * frames / sr) % TWO_PI
        self._ph_r = (self._ph_r + TWO_PI * f_r * frames / sr) % TWO_PI
        beats_l = np.sin(ph_l)
        beats_r = np.sin(ph_r)

        # --- Brown noise (hər kanal MÜSTƏQİL) ---
        brown_l, self._brown_l = self._brown(frames, self._brown_l)
        brown_r, self._brown_r = self._brown(frames, self._brown_r)

        bg_gain = master * self._gain * self._duck
        left = bg_gain * (0.5 * beat_vol * beats_l + 0.9 * noise_vol * brown_l)
        right = bg_gain * (0.5 * beat_vol * beats_r + 0.9 * noise_vol * brown_r)

        # --- Oddball tonu (hər iki kanala eyni - diotik) ---
        if tone is not None:
            pos = tone["pos"]
            m = min(frames, tone["total"] - pos)
            if m > 0:
                idx = np.arange(pos, pos + m, dtype=np.float64)
                fade = int(0.008 * sr)
                env = np.minimum(1.0, np.minimum(idx / fade, (tone["total"] - idx) / fade))
                sig = 0.55 * max(master, 0.25) * env * np.sin(TWO_PI * tone["freq"] * idx / sr)
                left[:m] += sig
                right[:m] += sig
                if pos == 0:
                    with self._lock:
                        self._onset_perf = t0 + latency
                tone["pos"] = pos + m
            if tone["pos"] >= tone["total"]:
                with self._lock:
                    if self._tone is tone:
                        self._tone = None

        outdata[:, 0] = np.tanh(left).astype(np.float32)
        outdata[:, 1] = np.tanh(right).astype(np.float32)
        self.last_level = float(np.sqrt(np.mean(left ** 2)))

    def _brown(self, frames: int, y0: float):
        """Sızan inteqrator: y[i] = a*y[i-1] + w[i]  (vektorlaşdırılmış)."""
        a = 0.995
        w = self._rng.standard_normal(frames)
        k = np.arange(frames, dtype=np.float64)
        pw = a ** k
        y = (a ** (k + 1)) * y0 + pw * np.cumsum(w / pw)
        return y * 0.09, float(y[-1])

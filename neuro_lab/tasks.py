"""
6 Neyro-Koqnitiv tapşırıq rejimi. Hamısı tkinter Canvas üzərində çəkilir,
hər sınaq üçün reaksiya müddəti (ms) və düzgünlük Session-a yazılır.

  a) GazeTask        - Gözlə Hədəf Tutma (yalnız MediaPipe iris izləməsi, siçansız)
  b) OddballTask     - Audial Oddball (440 Hz standart / 880 Hz fərqli, Space)
  c) AntiSaccadeTask - Anti-Sakkada (solda fiqur -> SAĞ ox, sağda fiqur -> SOL ox)
  d) FlankerTask     - Flanker (yalnız mərkəzi oxun istiqaməti)
  e) DualTask        - Sol əl: A/D ilə kürə balansı, sağ əl: siçanla nöqtə klikləmə
  f) TimeEstimation  - Maneə arxasında gizlənən obyektin çıxış anını təxmin et (Space)
"""
from __future__ import annotations

import math
import random
import statistics
import time
import traceback
from time import perf_counter

import numpy as np

BG = "#05080c"
FG = "#d7e3ee"
DIM = "#6b7f93"
CYAN = "#22d3ee"
GREEN = "#34d399"
RED = "#f87171"
AMBER = "#fbbf24"
VIOLET = "#a78bfa"


class TaskContext:
    """Tapşırıqların istifadə etdiyi ortaq obyektlər."""

    def __init__(self, canvas, session, audio, bio, on_status, on_finish):
        self.canvas = canvas
        self.session = session
        self.audio = audio
        self.bio = bio
        self.on_status = on_status
        self.on_finish = on_finish


class BaseTask:
    name = "Tapşırıq"
    instruction = ""
    stat_names: list[str] | None = None

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self.c = ctx.canvas
        self.running = False
        self.trial_idx = 0
        self._job = None
        self._last = 0.0

    # ------------------------------------------------------------- ölçülər
    @property
    def W(self) -> int:
        return max(300, self.c.winfo_width())

    @property
    def H(self) -> int:
        return max(240, self.c.winfo_height())

    # ------------------------------------------------------------ həyat dövrü
    def start(self) -> None:
        self.running = True
        self.trial_idx = 0
        self.c.delete("all")
        self._last = perf_counter()
        self.on_start()
        self._loop()

    def _loop(self) -> None:
        if not self.running:
            return
        now = perf_counter()
        dt = min(0.1, now - self._last)
        self._last = now
        try:
            self.update(now, dt)
        except Exception:
            traceback.print_exc()
            self.stop(completed=False)
            return
        if self.running:
            self._job = self.c.after(16, self._loop)

    def stop(self, completed: bool = False) -> None:
        if not self.running and not completed:
            return
        self.running = False
        if self._job is not None:
            try:
                self.c.after_cancel(self._job)
            except Exception:
                pass
            self._job = None
        self.on_stop()
        self.ctx.session.log_task_run(self.name, completed)
        self.show_summary(completed)
        self.ctx.on_finish(self, completed)

    def finish(self) -> None:
        self.stop(completed=True)

    # -------------------------------------------------------------- yardımçılar
    def record(self, stimulus, response, correct, rt_ms, extra="", task=None) -> None:
        self.trial_idx += 1
        self.ctx.session.add_trial(task or self.name, self.trial_idx, str(stimulus),
                                   str(response), bool(correct), rt_ms, extra)

    def status(self, text: str) -> None:
        self.ctx.on_status(text)

    def text(self, x, y, s, size=16, color=FG, bold=False, font="Segoe UI", **kw):
        return self.c.create_text(x, y, text=s, fill=color,
                                  font=(font, size, "bold" if bold else "normal"), **kw)

    def show_summary(self, completed: bool) -> None:
        self.c.delete("all")
        W, H = self.W, self.H
        self.text(W / 2, H * 0.14, ("✔ Tapşırıq tamamlandı" if completed else "■ Tapşırıq dayandırıldı"),
                  20, GREEN if completed else AMBER, True)
        y = H * 0.30
        for nm in (self.stat_names or [self.name]):
            s = self.ctx.session.stats(nm)
            self.text(W / 2, y, nm, 14, CYAN, True)
            rt = f"{s['mean_rt']} ms" if s["mean_rt"] is not None else "—"
            sd = f"±{s['sd_rt']}" if s["sd_rt"] is not None else ""
            self.text(W / 2, y + 28, f"Sınaq: {s['n']}   Səhv: {s['errors']} ({s['error_pct']}%)   "
                                     f"Orta RT: {rt} {sd}", 13, FG)
            y += 80

    # ---------------------------------------------------------------- override
    def on_start(self) -> None: ...
    def on_stop(self) -> None: ...
    def update(self, now: float, dt: float) -> None: ...
    def on_key(self, keysym: str) -> None: ...
    def on_key_release(self, keysym: str) -> None: ...
    def on_click(self, x: float, y: float) -> None: ...


# =========================================================================
# (a) Gözlə Hədəf Tutma
# =========================================================================
class GazeTask(BaseTask):
    name = "Gözlə Hədəf Tutma (Gaze Control)"
    instruction = ("Siçan istifadə olunmur. Əvvəl 5 nöqtəli baxış kalibrləməsi: başınızı sabit saxlayıb "
                   "yanan nöqtələrə baxın. Sonra yanan dairəyə 1 SANİYƏ fasiləsiz baxaraq hədəfi vurun. "
                   "(R - kalibrləməni təkrarla)")
    N_TRIALS = 8
    DWELL = 1.0
    TIMEOUT = 10.0
    CALIB_PTS = [(0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)]

    def on_start(self) -> None:
        self._warn = None
        self.begin_calibration()

    def begin_calibration(self) -> None:
        self.phase = "calib"
        self.cp = 0
        self.cp_t0 = perf_counter()
        self.samples: list = []
        self.feats: list = []
        self.targets: list = []
        self.coef = None
        self.cursor = None

    def _fit(self) -> bool:
        if len(self.feats) < 4:
            return False
        A = np.array([[f[0], f[1], 1.0] for f in self.feats])
        T = np.array(self.targets)
        cx, *_ = np.linalg.lstsq(A, T[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, T[:, 1], rcond=None)
        self.coef = (cx, cy)
        return True

    def _map(self, g):
        cx, cy = self.coef
        v = np.array([g[0], g[1], 1.0])
        return float(np.clip(v @ cx, -0.05, 1.05)), float(np.clip(v @ cy, -0.05, 1.05))

    def new_target(self, now: float) -> None:
        W, H = self.W, self.H
        self.tx = random.uniform(0.15, 0.85) * W
        self.ty = random.uniform(0.18, 0.82) * H
        self.t_on = now
        self.dwell = 0.0
        self.first_fix = None
        self.phase = "target"

    def update(self, now: float, dt: float) -> None:
        W, H = self.W, self.H
        m = self.ctx.bio.get_metrics()
        g = m.gaze_raw if m.face_found else None
        self.c.delete("all")

        if not m.camera_ok:
            self.text(W / 2, H / 2, "Kamera mövcud deyil - bu test üçün kamera lazımdır", 15, RED)
            if self._warn is None:
                self._warn = now
            elif now - self._warn > 3:
                self.stop(False)
            return
        self._warn = None

        # ---------- kalibrləmə ----------
        if self.phase == "calib":
            px, py = self.CALIB_PTS[self.cp]
            X, Y = px * W, py * H
            el = now - self.cp_t0
            pulse = 14 + 4 * math.sin(el * 6)
            self.c.create_oval(X - pulse, Y - pulse, X + pulse, Y + pulse, outline=AMBER, width=3)
            self.c.create_oval(X - 5, Y - 5, X + 5, Y + 5, fill=AMBER, outline="")
            self.text(W / 2, 24, f"Kalibrləmə {self.cp + 1}/{len(self.CALIB_PTS)} - nöqtəyə baxın",
                      13, DIM)
            if g is None:
                self.text(W / 2, H - 24, "Üz tapılmadı - kameraya baxın", 12, RED)
            if 0.9 < el < 2.3 and g is not None:
                self.samples.append(g)
            if el >= 2.4:
                if len(self.samples) >= 8:
                    arr = np.array(self.samples)
                    self.feats.append((float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))))
                    self.targets.append((px, py))
                    self.cp += 1
                self.samples = []
                self.cp_t0 = now
                if self.cp >= len(self.CALIB_PTS):
                    if self._fit():
                        self.phase = "iti"
                        self.iti_until = now + 1.0
                    else:
                        self.begin_calibration()
            self.status("Gaze: kalibrləmə")
            return

        # ---------- baxış kursoru ----------
        if g is not None and self.coef is not None:
            nx, ny = self._map(g)
            sx, sy = nx * W, ny * H
            if self.cursor is None:
                self.cursor = [sx, sy]
            else:
                self.cursor[0] += (sx - self.cursor[0]) * 0.25
                self.cursor[1] += (sy - self.cursor[1]) * 0.25

        if self.phase == "iti":
            self.text(W / 2, H / 2, "Hazır olun...", 16, DIM)
            if now >= self.iti_until:
                if self.trial_idx >= self.N_TRIALS:
                    self.finish()
                    return
                self.new_target(now)

        elif self.phase == "target":
            r = 36
            inside = False
            if g is not None and self.cursor is not None:
                d = math.hypot(self.cursor[0] - self.tx, self.cursor[1] - self.ty)
                inside = d <= r * 1.9
            if inside:
                if self.first_fix is None:
                    self.first_fix = now - self.t_on
                self.dwell += dt
            else:
                self.dwell = max(0.0, self.dwell - 1.5 * dt)
            # çəkmə
            glow = 0.5 + 0.5 * math.sin(now * 8)
            self.c.create_oval(self.tx - r - 10 * glow, self.ty - r - 10 * glow,
                               self.tx + r + 10 * glow, self.ty + r + 10 * glow,
                               outline="#7a5d12", width=2)
            self.c.create_oval(self.tx - r, self.ty - r, self.tx + r, self.ty + r,
                               fill="#f5c542", outline=AMBER, width=3)
            if self.dwell > 0:
                self.c.create_arc(self.tx - r - 8, self.ty - r - 8, self.tx + r + 8, self.ty + r + 8,
                                  start=90, extent=-360 * min(1.0, self.dwell / self.DWELL),
                                  style="arc", outline=GREEN, width=5)
            if self.dwell >= self.DWELL:
                rt = (now - self.t_on) * 1000
                ff = f"first_fix_ms={self.first_fix * 1000:.0f}" if self.first_fix else ""
                self.record("hədəf", "baxış 1s", True, rt, ff)
                self.phase = "iti"
                self.iti_until = now + 0.8
            elif now - self.t_on > self.TIMEOUT:
                self.record("hədəf", "vaxt bitdi", False, None, "timeout")
                self.phase = "iti"
                self.iti_until = now + 0.8
            if g is None:
                self.text(W / 2, H - 20, "Üz tapılmadı", 12, RED)

        # kursor
        if self.cursor is not None:
            cx, cy = self.cursor
            self.c.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline=CYAN, width=2)
            self.c.create_oval(cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5, fill=CYAN, outline="")
        self.status(f"Gaze: hədəf {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}")

    def on_key(self, keysym: str) -> None:
        if keysym.lower() == "r":
            self.begin_calibration()


# =========================================================================
# (b) Audial Oddball
# =========================================================================
class OddballTask(BaseTask):
    name = "Audial Oddball Testi"
    instruction = ("Qulaqlıq taxın. Standart 440 Hz tonlar arasında təsadüfi 880 Hz (yüksək) ton eşidən "
                   "kimi SPACE basın. Standart tonlara basmayın.")
    N_TRIALS = 70
    STD, DEV = 440.0, 880.0

    def on_start(self) -> None:
        self.flash_until = 0.0
        self.hits = self.misses = self.fas = 0
        if not self.ctx.audio.available:
            self.c.create_text(self.W / 2, self.H / 2, fill=RED, font=("Segoe UI", 15),
                               text="Audio cihaz mövcud deyil (sounddevice) - test işləmir")
            self.c.after(2500, lambda: self.stop(False))
            self.seq = []
            self.cur = None
            self.next_time = 1e18
            return
        self.ctx.audio.set_oddball_mode(True)
        seq = []
        for i in range(self.N_TRIALS):
            seq.append(i >= 4 and (not seq[-1]) and random.random() < 0.18)
        if sum(seq) < 6:                      # ən azı 6 fərqli ton
            for i in range(10, self.N_TRIALS, 11):
                seq[i] = True
        self.seq = seq
        self.cur = None
        self.next_time = perf_counter() + 2.0
        self.flash_until = 0.0
        self.hits = self.misses = self.fas = 0
        self.draw_idle()

    def on_stop(self) -> None:
        self.ctx.audio.set_oddball_mode(False)

    def draw_idle(self) -> None:
        self.c.delete("all")
        W, H = self.W, self.H
        self.text(W / 2, H / 2 - 30, "🎧", 54, CYAN)
        self.text(W / 2, H / 2 + 40, "Dinləyin...  fərqli (yüksək) ton → SPACE", 15, FG)
        self.text(W / 2, H / 2 + 72,
                  f"Ton {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}", 12, DIM)

    def _resolve(self) -> None:
        cur = self.cur
        if cur is None:
            return
        pressed = cur["rt"] is not None
        if cur["dev"]:
            correct = pressed
            self.hits += int(correct)
            self.misses += int(not correct)
        else:
            correct = not pressed
            self.fas += int(not correct)
        self.record(f"{cur['freq']:.0f} Hz ({'fərqli' if cur['dev'] else 'standart'})",
                    "SPACE" if pressed else "—", correct, cur["rt"] if cur["dev"] and pressed else cur["rt"],
                    "" if correct else ("miss" if cur["dev"] else "false_alarm"))
        self.cur = None

    def update(self, now: float, dt: float) -> None:
        cur = self.cur
        if cur and cur["onset"] is None:
            o = self.ctx.audio.consume_onset()
            if o is not None:
                cur["onset"] = o
            elif now - cur["req"] > 0.15:
                cur["onset"] = cur["req"]
        if now >= self.next_time:
            self._resolve()
            if len(self.seq) and self.trial_idx >= self.N_TRIALS:
                self.finish()
                return
            dev = self.seq[self.trial_idx]
            freq = self.DEV if dev else self.STD
            if self.ctx.audio.play_tone(freq):
                self.cur = {"dev": dev, "freq": freq, "req": now, "onset": None, "rt": None}
            self.next_time = now + random.uniform(1.1, 1.9)
            self.draw_idle()
        if self.flash_until and now > self.flash_until:
            self.flash_until = 0.0
            self.draw_idle()
        self.status(f"Oddball: ton {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}  "
                    f"✔{self.hits}  ✖{self.misses}  yalançı:{self.fas}")

    def on_key(self, keysym: str) -> None:
        if keysym != "space" or not self.cur:
            return
        cur = self.cur
        if cur["onset"] is None or cur["rt"] is not None:
            return
        dt = perf_counter() - cur["onset"]
        if dt < 0.1:
            return
        cur["rt"] = dt * 1000
        self.c.delete("all")
        self.text(self.W / 2, self.H / 2, "●", 60, GREEN if cur["dev"] else RED)
        self.flash_until = perf_counter() + 0.2


# =========================================================================
# (c) Anti-Sakkada
# =========================================================================
class AntiSaccadeTask(BaseTask):
    name = "Anti-Sakkada Testi"
    instruction = ("Mərkəzdəki + işarəsinə baxın. Solda qıcıqlandırıcı fiqur çıxanda ona BAXMAYIN - "
                   "əks istiqamətə, yəni SAĞ ox düyməsinə basın. Sağda çıxarsa SOL ox.")
    N_TRIALS = 40

    def on_start(self) -> None:
        self.phase = "fix"
        self.until = perf_counter() + random.uniform(1.0, 2.0)
        self.side = None
        self.t_on = 0.0
        self.fb = ""
        self.ok_n = 0
        self.draw()

    def draw(self, cue=False) -> None:
        self.c.delete("all")
        W, H = self.W, self.H
        cx, cy = W / 2, H / 2
        self.c.create_line(cx - 14, cy, cx + 14, cy, fill=FG, width=3)
        self.c.create_line(cx, cy - 14, cx, cy + 14, fill=FG, width=3)
        if cue and self.side:
            x = cx + (-1 if self.side == "L" else 1) * W * 0.33
            self.c.create_polygon(x, cy - 34, x + 34, cy, x, cy + 34, x - 34, cy,
                                  fill=RED, outline="#ffb4b4", width=2)
        if self.fb:
            self.text(cx, cy + 90, self.fb, 16, GREEN if self.fb.startswith("✔") else RED, True)

    def update(self, now: float, dt: float) -> None:
        if self.phase == "fix" and now >= self.until:
            if self.trial_idx >= self.N_TRIALS:
                self.finish()
                return
            self.side = random.choice("LR")
            self.phase = "cue"
            self.t_on = now
            self.fb = ""
            self.draw(cue=True)
        elif self.phase == "cue":
            if now - self.t_on > 0.3:
                self.draw(cue=False)           # fiqur qısa göstərilir
            if now - self.t_on > 1.5:
                self.record(f"fiqur {self.side}", "—", False, None, "omission")
                self.fb = "✖ Cavab yoxdur"
                self.next_trial(now)
        elif self.phase == "fb" and now >= self.until:
            self.phase = "fix"
            self.fb = ""
            self.until = now + random.uniform(1.0, 2.0)
            self.draw()
        self.status(f"Anti-sakkada: {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}  "
                    f"düzgün: {self.ok_n}")

    def next_trial(self, now: float) -> None:
        self.phase = "fb"
        self.until = now + 0.6
        self.draw()

    def on_key(self, keysym: str) -> None:
        if self.phase != "cue" or keysym not in ("Left", "Right"):
            return
        now = perf_counter()
        rt = (now - self.t_on) * 1000
        want = "Right" if self.side == "L" else "Left"
        ok = keysym == want
        self.ok_n += int(ok)
        self.record(f"fiqur {self.side}", keysym, ok, rt, "" if ok else "prosaccade_error")
        self.fb = f"✔ {rt:.0f} ms" if ok else "✖ Əks istiqamət!"
        self.next_trial(now)


# =========================================================================
# (d) Flanker
# =========================================================================
class FlankerTask(BaseTask):
    name = "Flanker Diqqət Testi"
    instruction = ("Beş oxdan yalnız MƏRKƏZDƏKİ oxun istiqamətini seçin: sol ox ← və ya sağ ox → düyməsi. "
                   "Yan oxlar yayındırıcıdır!")
    N_TRIALS = 48

    def on_start(self) -> None:
        kinds = ["cong", "incong"] * (self.N_TRIALS // 2)
        random.shuffle(kinds)
        self.kinds = kinds
        self.phase = "fix"
        self.until = perf_counter() + 0.8
        self.fb = ""
        self.ok_n = 0
        self.draw()

    def draw(self, stim: str | None = None) -> None:
        self.c.delete("all")
        W, H = self.W, self.H
        if stim:
            self.text(W / 2, H / 2, " ".join(stim), 66, FG, True, font="Consolas")
        else:
            self.text(W / 2, H / 2, "+", 44, DIM)
        if self.fb:
            self.text(W / 2, H / 2 + 110, self.fb, 16, GREEN if self.fb.startswith("✔") else RED, True)

    def update(self, now: float, dt: float) -> None:
        if self.phase == "fix" and now >= self.until:
            if self.trial_idx >= self.N_TRIALS:
                self.finish()
                return
            self.center = random.choice("<>")
            other = self.center if self.kinds[self.trial_idx] == "cong" else ("<" if self.center == ">" else ">")
            self.stim = other * 2 + self.center + other * 2
            self.kind = self.kinds[self.trial_idx]
            self.phase = "stim"
            self.fb = ""
            self.t_on = now
            self.draw(self.stim)
        elif self.phase == "stim" and now - self.t_on > 1.5:
            self.record(self.stim, "—", False, None, f"{self.kind};omission")
            self.fb = "✖ Cavab yoxdur"
            self._to_fb(now)
        elif self.phase == "fb" and now >= self.until:
            self.phase = "fix"
            self.fb = ""
            self.until = now + random.uniform(0.5, 1.0)
            self.draw()
        self.status(f"Flanker: {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}  düzgün: {self.ok_n}")

    def _to_fb(self, now: float) -> None:
        self.phase = "fb"
        self.until = now + 0.5
        self.draw()

    def on_key(self, keysym: str) -> None:
        if self.phase != "stim" or keysym not in ("Left", "Right"):
            return
        now = perf_counter()
        rt = (now - self.t_on) * 1000
        ok = (keysym == "Left") == (self.center == "<")
        self.ok_n += int(ok)
        self.record(self.stim, keysym, ok, rt, self.kind)
        self.fb = f"✔ {rt:.0f} ms" if ok else "✖ Səhv"
        self._to_fb(now)

    def show_summary(self, completed: bool) -> None:
        super().show_summary(completed)
        rows = [r for r in self.ctx.session.records if r["task"] == self.name and r["correct"]
                and r["rt_ms"] is not None]
        c = [r["rt_ms"] for r in rows if r["extra"] == "cong"]
        i = [r["rt_ms"] for r in rows if r["extra"] == "incong"]
        if c and i:
            self.text(self.W / 2, self.H * 0.62,
                      f"Flanker effekti (uyğunsuz − uyğun): {statistics.fmean(i) - statistics.fmean(c):+.0f} ms",
                      13, AMBER)


# =========================================================================
# (e) Dual-Task
# =========================================================================
class DualTask(BaseTask):
    name = "İkili Tapşırıq (Dual-Task)"
    stat_names = ["Dual-Task: Nöqtə (siçan)", "Dual-Task: Balans (klaviatura)"]
    instruction = ("SOL əl: A / D düymələri ilə yellənən kürəni şaquli vəziyyətdə (yaşıl zonada) saxlayın. "
                   "SAĞ əl: siçanla yanan nöqtələri tez klikləyin. Müddət: 60 saniyə.")
    DURATION = 60.0
    DOT_LIFE = 2.4
    WIN = 5.0
    ZONE = 0.35
    FALL = 1.0

    def on_start(self) -> None:
        self.t_start = perf_counter()
        self.theta = 0.05
        self.omega = 0.0
        self.keys: set = set()
        self.dots: list = []
        self.next_dot = self.t_start + 1.0
        self.next_kick = self.t_start + 1.5
        self.win_t = 0.0
        self.win_in = 0.0
        self.falls = 0
        self.fall_win = 0
        self.wrong_clicks = 0
        self.hits = self.miss = 0
        self.dot_n = 0

    def update(self, now: float, dt: float) -> None:
        el = now - self.t_start
        if el >= self.DURATION:
            self._close_window(final=True)
            self.finish()
            return
        W, H = self.W, self.H

        # --- fizika: tərs rəqqas ---
        u = (1 if ("d" in self.keys or "D" in self.keys) else 0) - \
            (1 if ("a" in self.keys or "A" in self.keys) else 0)
        steps = max(1, int(dt / 0.004))
        h = dt / steps
        for _ in range(steps):
            acc = 5.2 * math.sin(self.theta) - 1.1 * self.omega + 9.0 * u
            self.omega += acc * h
            self.theta += self.omega * h
        if now >= self.next_kick:
            self.omega += random.uniform(-0.9, 0.9)
            self.next_kick = now + random.uniform(0.8, 1.6)
        if abs(self.theta) > self.FALL:
            self.falls += 1
            self.fall_win += 1
            self.theta, self.omega = 0.0, 0.0
        self.win_t += dt
        if abs(self.theta) <= self.ZONE:
            self.win_in += dt
        if self.win_t >= self.WIN:
            self._close_window()

        # --- nöqtələr ---
        if now >= self.next_dot and len(self.dots) < 2:
            self.dots.append({"x": random.uniform(0.08, 0.92) * W, "y": random.uniform(0.10, 0.50) * H,
                              "t": now})
            self.next_dot = now + random.uniform(1.2, 2.2)
        for d in list(self.dots):
            if now - d["t"] > self.DOT_LIFE:
                self.dots.remove(d)
                self.dot_n += 1
                self.miss += 1
                self.record("nöqtə", "—", False, None, "timeout", task=self.stat_names[0])

        # --- çəkmə ---
        self.c.delete("all")
        for d in self.dots:
            life = 1 - (now - d["t"]) / self.DOT_LIFE
            r = 22
            self.c.create_oval(d["x"] - r, d["y"] - r, d["x"] + r, d["y"] + r, fill="#f5c542",
                               outline=AMBER, width=3)
            self.c.create_arc(d["x"] - r - 7, d["y"] - r - 7, d["x"] + r + 7, d["y"] + r + 7,
                              start=90, extent=360 * life, style="arc", outline=RED, width=3)
        bx, by = W / 2, H * 0.93
        L = H * 0.26
        zx = L * math.sin(self.ZONE)
        self.c.create_polygon(bx, by, bx - zx - 2, by - L * math.cos(self.ZONE),
                              bx + zx + 2, by - L * math.cos(self.ZONE), fill="#0f2a22", outline="")
        self.c.create_line(bx - 90, by, bx + 90, by, fill=DIM, width=3)
        px, py = bx + L * math.sin(self.theta), by - L * math.cos(self.theta)
        col = GREEN if abs(self.theta) <= self.ZONE else (AMBER if abs(self.theta) < 0.7 else RED)
        self.c.create_line(bx, by, px, py, fill=DIM, width=4)
        self.c.create_oval(px - 16, py - 16, px + 16, py + 16, fill=col, outline="white", width=2)
        self.text(60, 20, f"⏱ {max(0, self.DURATION - el):.0f} s", 13, DIM)
        self.text(W - 120, 20, f"A ◄  ► D   düşmə: {self.falls}", 12, DIM)
        self.status(f"Dual: nöqtə ✔{self.hits} ✖{self.miss} | balans düşmə {self.falls} | "
                    f"qalan {max(0, self.DURATION - el):.0f}s")

    def _close_window(self, final: bool = False) -> None:
        if self.win_t < 1.0:
            return
        frac = self.win_in / self.win_t
        ok = frac >= 0.6 and self.fall_win == 0
        self.record("balans", "A/D", ok, None, f"zonada={frac * 100:.0f}%; düşmə={self.fall_win}",
                    task=self.stat_names[1])
        self.win_t = self.win_in = 0.0
        self.fall_win = 0

    def on_key(self, keysym: str) -> None:
        self.keys.add(keysym)

    def on_key_release(self, keysym: str) -> None:
        self.keys.discard(keysym)

    def on_click(self, x: float, y: float) -> None:
        now = perf_counter()
        for d in self.dots:
            if math.hypot(x - d["x"], y - d["y"]) <= 28:
                self.dots.remove(d)
                self.hits += 1
                self.dot_n += 1
                self.record("nöqtə", "klik", True, (now - d["t"]) * 1000, "", task=self.stat_names[0])
                return
        self.wrong_clicks += 1


# =========================================================================
# (f) Zaman Təxmini
# =========================================================================
class TimeEstimationTask(BaseTask):
    name = "Zaman Təxmini (Time Estimation)"
    instruction = ("Hərəkətli kürə maneənin arxasına girib görünməz olur. Onun maneənin O BİR TƏRƏFİNDƏN "
                   "çıxacağı anı zehni təxmin edin və həmin anda SPACE basın.")
    N_TRIALS = 12

    def on_start(self) -> None:
        self.phase = "ready"
        self.until = perf_counter() + 1.0
        self.ok_n = 0
        self.setup_trial()

    def setup_trial(self) -> None:
        W, H = self.W, self.H
        self.dir = random.choice([1, -1])
        self.occ_w = random.uniform(0.18, 0.28) * W
        self.occ_l = W / 2 - self.occ_w / 2
        self.occ_r = self.occ_l + self.occ_w
        self.v = random.uniform(0.26, 0.45) * W      # piksel/san
        self.x0 = 0.05 * W if self.dir == 1 else 0.95 * W
        enter = self.occ_l if self.dir == 1 else self.occ_r
        self.t_hide_rel = abs(enter - self.x0) / self.v
        self.dur = self.occ_w / self.v               # gizli qalma müddəti (san)
        self.t_exit_rel = self.t_hide_rel + self.dur
        self.fb = ""
        self.t0 = None
        self.press_rel = None

    def pos(self, rel: float) -> float:
        return self.x0 + self.dir * self.v * rel

    def update(self, now: float, dt: float) -> None:
        W, H = self.W, self.H
        cy = H / 2
        if self.phase == "ready" and now >= self.until:
            if self.trial_idx >= self.N_TRIALS:
                self.finish()
                return
            self.phase = "run"
            self.t0 = now
        rel = (now - self.t0) if self.t0 else 0.0

        if self.phase == "run":
            if rel > self.t_exit_rel + 1.5:
                self.record(f"{self.dur * 1000:.0f} ms", "—", False, None, "timeout")
                self.fb = "✖ Cavab yoxdur"
                self._begin_fb(now, rel)
        elif self.phase == "fb" and now >= self.until:
            self.phase = "ready"
            self.until = now + 0.8
            self.setup_trial()
            rel = 0.0

        # ---- çəkmə ----
        self.c.delete("all")
        self.c.create_line(0, cy + 40, W, cy + 40, fill="#1b2733", width=2)
        x = self.pos(rel) if self.phase in ("run", "fb") else self.x0
        hidden = self.occ_l <= x <= self.occ_r
        if self.phase == "ready":
            visible = True
        elif self.phase == "run":
            visible = rel < self.t_hide_rel        # gizlənəndən sonra görünmür
        else:
            visible = not hidden                   # əks-əlaqə: real mövqe göstərilir
        if visible and -30 < x < W + 30:
            self.c.create_oval(x - 16, cy - 16, x + 16, cy + 16, fill=CYAN, outline="white", width=2)
        self.c.create_rectangle(self.occ_l, cy - H * 0.17, self.occ_r, cy + H * 0.17,
                                fill="#16212d", outline=VIOLET, width=3)
        self.text((self.occ_l + self.occ_r) / 2, cy, "MANEƏ", 14, VIOLET, True)
        if self.phase == "fb" and self.press_rel is not None:
            ex = self.occ_r if self.dir == 1 else self.occ_l
            self.c.create_line(ex, cy - H * 0.2, ex, cy + H * 0.2, fill=GREEN, width=2, dash=(4, 3))
        if self.fb:
            self.text(W / 2, H * 0.82, self.fb, 15,
                      GREEN if self.fb.startswith("✔") else AMBER, True)
        self.text(W / 2, 22, f"Sınaq {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}", 12, DIM)
        self.status(f"Zaman təxmini: {min(self.trial_idx + 1, self.N_TRIALS)}/{self.N_TRIALS}  düzgün: {self.ok_n}")

    def _begin_fb(self, now: float, rel: float) -> None:
        self.phase = "fb"
        self.until = now + max(0.0, self.t_exit_rel - rel) + 1.6

    def on_key(self, keysym: str) -> None:
        if keysym != "space" or self.phase != "run":
            return
        now = perf_counter()
        rel = now - self.t0
        if rel < self.t_hide_rel:
            return                                    # obyekt hələ görünür - sayılmır
        self.press_rel = rel
        est = rel - self.t_hide_rel                   # təxmin edilən gizli müddət
        err = (est - self.dur) * 1000                 # + gec, − tez
        tol = max(150.0, 0.15 * self.dur * 1000)
        ok = abs(err) <= tol
        self.ok_n += int(ok)
        pct = abs(err) / (self.dur * 1000) * 100
        self.record(f"{self.dur * 1000:.0f} ms", f"{est * 1000:.0f} ms", ok, est * 1000,
                    f"xəta={err:+.0f}ms; xəta%={pct:.1f}; tolerans=±{tol:.0f}ms")
        self.fb = (f"{'✔' if ok else '•'} Təxmin {est * 1000:.0f} ms | real {self.dur * 1000:.0f} ms | "
                   f"{'gec' if err > 0 else 'tez'} {abs(err):.0f} ms")
        self._begin_fb(now, rel)


TASKS = [
    ("Gözlə Hədəf Tutma (Gaze Control)", GazeTask),
    ("Audial Oddball Testi", OddballTask),
    ("Anti-Sakkada Testi", AntiSaccadeTask),
    ("Flanker Diqqət Testi", FlankerTask),
    ("İkili Tapşırıq (Dual-Task)", DualTask),
    ("Zaman Təxmini (Time Estimation)", TimeEstimationTask),
]

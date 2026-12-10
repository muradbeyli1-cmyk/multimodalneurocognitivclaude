"""
Multimodal Neyro-Koqnitiv İzləmə və Adaptiv Audio Laboratoriyası
================================================================
İşə salmaq:   python main.py
"""
from __future__ import annotations

import os
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox

import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from audio_engine import AudioEngine  # noqa: E402
from biometrics import BiometricsEngine  # noqa: E402
from ble_watch import BleHeartRate  # noqa: E402
from cognitive import CognitiveLoadEngine, EEGSimulator  # noqa: E402
from report import write_report  # noqa: E402
from session import Session  # noqa: E402
from tasks import BG as CANVAS_BG, TASKS, TaskContext  # noqa: E402

# ------------------------------------------------------------------ tema
C_BG = "#080c11"
C_PANEL = "#0f151d"
C_PANEL2 = "#141c27"
C_BORDER = "#1f2b3a"
C_TEXT = "#d7e3ee"
C_DIM = "#6b7f93"
C_CYAN = "#22d3ee"
C_GREEN = "#34d399"
C_AMBER = "#fbbf24"
C_RED = "#f87171"
C_VIOLET = "#a78bfa"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

BEAT_PRESETS = {
    "Delta 2 Hz - dərin istirahət": 2.0,
    "Teta 6 Hz - meditasiya": 6.0,
    "Alfa 10 Hz - sakit fokus": 10.0,
    "Beta 16 Hz - oyaqlıq": 16.0,
    "Beta 20 Hz - intensiv diqqət": 20.0,
}


class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Neyro-Koqnitiv İzləmə və Adaptiv Audio Laboratoriyası")
        self.geometry("1680x940")
        self.minsize(1280, 760)
        self.configure(fg_color=C_BG)

        # ---------------- xidmətlər ----------------
        self.session = Session()
        self.audio = AudioEngine()
        self.bio = BiometricsEngine(0)
        self.ble = BleHeartRate()
        self.cog = CognitiveLoadEngine()
        self.eeg = EEGSimulator()
        self.task = None
        self.cli_hist: deque = deque(maxlen=180)
        self._last_eeg = time.perf_counter()
        self._cam_img = None
        self._last_ble_devices: dict = {}
        self._hr_now = None
        self._hr_src = "—"
        self.session.snapshot_fn = lambda: {"cli": round(self.cog.cli, 1), "hr": self._hr_now}

        self._build_ui()

        self.audio.start()
        self._refresh_audio_status()
        self._apply_audio()
        self.bio.start()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<KeyPress>", self._on_key)
        self.bind("<KeyRelease>", self._on_key_release)

        self.after(50, self._loop_camera)
        self.after(250, self._loop_metrics)
        self.after(1000, self._loop_second)
        self.after(120, self._loop_eeg)
        self.after(300, self._loop_plot)
        self.after(500, self._loop_ble)

    # =================================================================== UI
    def _panel(self, parent, title: str, color: str = C_CYAN) -> ctk.CTkFrame:
        f = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=10, border_width=1,
                         border_color=C_BORDER)
        ctk.CTkLabel(f, text=title, font=ctk.CTkFont("Consolas", 12, "bold"),
                     text_color=color).pack(anchor="w", padx=12, pady=(8, 2))
        return f

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=26, uniform="c")
        self.grid_columnconfigure(1, weight=46, uniform="c")
        self.grid_columnconfigure(2, weight=28, uniform="c")
        self.grid_rowconfigure(1, weight=1)

        # ------- başlıq -------
        top = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=48)
        top.grid(row=0, column=0, columnspan=3, sticky="ew")
        ctk.CTkLabel(top, text="◈  NEURO-COGNITIVE LAB", font=ctk.CTkFont("Consolas", 18, "bold"),
                     text_color=C_CYAN).pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(top, text="Multimodal İzləmə · Adaptiv Audio · Koqnitiv Tapşırıqlar",
                     font=ctk.CTkFont("Segoe UI", 12), text_color=C_DIM).pack(side="left", padx=8)
        self.btn_report = ctk.CTkButton(top, text="■ Sessiyanı bitir və CSV hesabat yaz", width=250,
                                        fg_color="#7f1d1d", hover_color="#991b1b",
                                        command=self._finish_session)
        self.btn_report.pack(side="right", padx=12, pady=8)
        self.lbl_clock = ctk.CTkLabel(top, text="00:00", font=ctk.CTkFont("Consolas", 14, "bold"),
                                      text_color=C_GREEN)
        self.lbl_clock.pack(side="right", padx=12)

        self._build_left()
        self._build_middle()
        self._build_right()

    # ------------------------------------------------------------ sol sütun
    def _build_left(self) -> None:
        col = ctk.CTkScrollableFrame(self, fg_color=C_BG, corner_radius=0)
        col.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=8)

        cam = self._panel(col, "KAMERA · IRIS TRACKING")
        cam.pack(fill="x", pady=(0, 8))
        self.lbl_cam = ctk.CTkLabel(cam, text="Kamera gözlənilir...", width=380, height=285,
                                    fg_color="#05080c", corner_radius=6, text_color=C_DIM)
        self.lbl_cam.pack(padx=10, pady=(2, 10))

        bio = self._panel(col, "BİOMETRİK GÖSTƏRİCİLƏR", C_GREEN)
        bio.pack(fill="x", pady=(0, 8))
        grid = ctk.CTkFrame(bio, fg_color="transparent")
        grid.pack(fill="x", padx=10, pady=(0, 8))
        grid.grid_columnconfigure(1, weight=1)
        self.val: dict[str, ctk.CTkLabel] = {}
        rows = [("status", "Status"), ("iris_l", "Sol iris (x,y)"), ("iris_r", "Sağ iris (x,y)"),
                ("blink", "Qırpma / dəq"), ("ear", "EAR (göz açıqlığı)"), ("yawn", "Əsnəmə"),
                ("head", "Baş: roll/pitch/yaw"), ("pulse", "Nəbz (BPM)"), ("psrc", "Nəbz mənbəyi"),
                ("fps", "FPS")]
        for i, (k, cap) in enumerate(rows):
            ctk.CTkLabel(grid, text=cap, font=ctk.CTkFont("Segoe UI", 11), text_color=C_DIM
                         ).grid(row=i, column=0, sticky="w", pady=1)
            lb = ctk.CTkLabel(grid, text="—", font=ctk.CTkFont("Consolas", 12, "bold"),
                              text_color=C_TEXT, anchor="e")
            lb.grid(row=i, column=1, sticky="e", pady=1, padx=(6, 0))
            self.val[k] = lb

        cal = self._panel(col, "KALİBRLƏMƏ (30 SAN)", C_AMBER)
        cal.pack(fill="x", pady=(0, 8))
        self.btn_cal = ctk.CTkButton(cal, text="▶ 30 saniyəlik Kalibrləmə", fg_color="#92400e",
                                     hover_color="#b45309", command=self._start_calibration)
        self.btn_cal.pack(fill="x", padx=12, pady=(2, 6))
        self.pb_cal = ctk.CTkProgressBar(cal, progress_color=C_AMBER)
        self.pb_cal.set(0)
        self.pb_cal.pack(fill="x", padx=12)
        self.lbl_cal = ctk.CTkLabel(cal, text="Kalibrləmə edilməyib", wraplength=330,
                                    font=ctk.CTkFont("Segoe UI", 11), text_color=C_DIM, justify="left")
        self.lbl_cal.pack(anchor="w", padx=12, pady=(4, 8))

        ble = self._panel(col, "BLUETOOTH SAAT (BLE · bleak)", C_VIOLET)
        ble.pack(fill="x", pady=(0, 8))
        r = ctk.CTkFrame(ble, fg_color="transparent")
        r.pack(fill="x", padx=12, pady=2)
        self.btn_scan = ctk.CTkButton(r, text="🔍 Saat axtar", width=120, fg_color="#4c1d95",
                                      hover_color="#5b21b6", command=self._ble_scan)
        self.btn_scan.pack(side="left")
        self.btn_conn = ctk.CTkButton(r, text="Qoş", width=70, fg_color="#14532d",
                                      hover_color="#166534", command=self._ble_connect)
        self.btn_conn.pack(side="left", padx=6)
        self.btn_disc = ctk.CTkButton(r, text="Ayır", width=70, fg_color="#334155",
                                      command=self.ble.disconnect)
        self.btn_disc.pack(side="left")
        self.opt_ble = ctk.CTkOptionMenu(ble, values=["(cihaz yoxdur)"], dynamic_resizing=False,
                                         fg_color=C_PANEL2, button_color=C_BORDER)
        self.opt_ble.pack(fill="x", padx=12, pady=4)
        self.lbl_ble = ctk.CTkLabel(ble, text=self.ble.status, wraplength=330, justify="left",
                                    font=ctk.CTkFont("Segoe UI", 11), text_color=C_DIM)
        self.lbl_ble.pack(anchor="w", padx=12, pady=(0, 8))
        if not self.ble.available:
            self.btn_scan.configure(state="disabled")
            self.btn_conn.configure(state="disabled")
            self.btn_disc.configure(state="disabled")

    # ---------------------------------------------------------- orta sütun
    def _build_middle(self) -> None:
        col = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=10, border_width=1, border_color=C_BORDER)
        col.grid(row=1, column=1, sticky="nsew", padx=4, pady=8)
        col.grid_rowconfigure(2, weight=1)
        col.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(col, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        ctk.CTkLabel(bar, text="TAPŞIRIQ", font=ctk.CTkFont("Consolas", 12, "bold"),
                     text_color=C_CYAN).pack(side="left")
        self.task_names = [n for n, _ in TASKS]
        self.opt_task = ctk.CTkOptionMenu(bar, values=self.task_names, width=330, fg_color=C_PANEL2,
                                          button_color=C_BORDER, command=self._on_task_select)
        self.opt_task.pack(side="left", padx=10)
        self.btn_start = ctk.CTkButton(bar, text="▶ Başlat", width=100, fg_color="#0e7490",
                                       hover_color="#0891b2", command=self._start_task)
        self.btn_start.pack(side="left")
        self.btn_stop = ctk.CTkButton(bar, text="■ Dayandır", width=100, fg_color="#334155",
                                      state="disabled", command=self._stop_task)
        self.btn_stop.pack(side="left", padx=6)

        self.lbl_instr = ctk.CTkLabel(col, text=TASKS[0][1].instruction, wraplength=720, justify="left",
                                      font=ctk.CTkFont("Segoe UI", 12), text_color=C_DIM)
        self.lbl_instr.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 6))

        holder = ctk.CTkFrame(col, fg_color=CANVAS_BG, corner_radius=8, border_width=1,
                              border_color=C_BORDER)
        holder.grid(row=2, column=0, sticky="nsew", padx=12, pady=4)
        self.canvas = tk.Canvas(holder, bg=CANVAS_BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self._draw_idle_canvas()

        self.lbl_status = ctk.CTkLabel(col, text="Hazır.", font=ctk.CTkFont("Consolas", 12),
                                       text_color=C_GREEN, anchor="w")
        self.lbl_status.grid(row=3, column=0, sticky="ew", padx=14, pady=(2, 0))
        self.txt_stats = ctk.CTkTextbox(col, height=130, fg_color=C_PANEL2,
                                        font=ctk.CTkFont("Consolas", 11), text_color=C_TEXT)
        self.txt_stats.grid(row=4, column=0, sticky="ew", padx=12, pady=(4, 12))
        self.txt_stats.insert("end", "Tapşırıq statistikası burada görünəcək (RT, səhv %)...")
        self.txt_stats.configure(state="disabled")

        ctx_canvas = self.canvas
        self.ctx = TaskContext(ctx_canvas, self.session, self.audio, self.bio,
                               self._set_status, self._on_task_finished)

    # ----------------------------------------------------------- sağ sütun
    def _build_right(self) -> None:
        col = ctk.CTkScrollableFrame(self, fg_color=C_BG, corner_radius=0)
        col.grid(row=1, column=2, sticky="nsew", padx=(4, 8), pady=8)

        gp = self._panel(col, "CANLI QRAFİKLƏR · KOQNİTİV YÜK İNDEKSİ")
        gp.pack(fill="x", pady=(0, 8))
        self.lbl_cli = ctk.CTkLabel(gp, text="CLI 0", font=ctk.CTkFont("Consolas", 30, "bold"),
                                    text_color=C_GREEN)
        self.lbl_cli.pack(anchor="w", padx=14)

        self.fig = Figure(figsize=(4.9, 5.4), dpi=90, facecolor=C_PANEL)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 1.7], hspace=0.38,
                                   left=0.13, right=0.97, top=0.93, bottom=0.08)
        self.ax1 = self.fig.add_subplot(gs[0])
        self.ax2 = self.fig.add_subplot(gs[1])
        for ax in (self.ax1, self.ax2):
            ax.set_facecolor("#0a0f15")
            ax.tick_params(colors=C_DIM, labelsize=7)
            for s in ax.spines.values():
                s.set_color(C_BORDER)
            ax.grid(color="#1a2432", linewidth=0.5)
        self.ax1.set_title("Koqnitiv Yük İndeksi (0-100)", color=C_TEXT, fontsize=9)
        self.ax1.set_ylim(0, 100)
        self.ax1.set_xlim(-120, 0)
        self.ax1.axhspan(0, 33, color="#34d399", alpha=0.06)
        self.ax1.axhspan(33, 66, color="#fbbf24", alpha=0.06)
        self.ax1.axhspan(66, 100, color="#f87171", alpha=0.07)
        (self.ln_cli,) = self.ax1.plot([], [], color=C_CYAN, lw=1.8)
        self.ax1.set_xlabel("san", color=C_DIM, fontsize=7, labelpad=0)

        self.ax2.set_title("Simulyasiya EEG: Teta · Alfa · Beta", color=C_TEXT, fontsize=9)
        self.ax2.set_xlim(-self.eeg.SECONDS, 0)
        self.ax2.set_ylim(-4.6, 4.6)
        self.ax2.set_yticks([3.0, 0.0, -3.0])
        self.ax2.set_yticklabels(["Beta", "Alfa", "Teta"], color=C_DIM, fontsize=8)
        self.ax2.set_xlabel("san", color=C_DIM, fontsize=7, labelpad=0)
        self.eeg_lines = {
            "Beta": (self.ax2.plot([], [], color=C_RED, lw=0.9)[0], 3.0),
            "Alfa": (self.ax2.plot([], [], color=C_GREEN, lw=0.9)[0], 0.0),
            "Teta": (self.ax2.plot([], [], color=C_VIOLET, lw=0.9)[0], -3.0),
        }
        self.txt_pow = self.ax2.text(0.99, 0.02, "", transform=self.ax2.transAxes, ha="right",
                                     va="bottom", color=C_DIM, fontsize=7, family="monospace")
        self.mpl = FigureCanvasTkAgg(self.fig, master=gp)
        self.mpl.get_tk_widget().pack(fill="x", padx=8, pady=(0, 8))

        ap = self._panel(col, "ƏDAPTİV AUDİO · BINAURAL BEATS + BROWN NOISE", C_AMBER)
        ap.pack(fill="x", pady=(0, 8))
        self.lbl_audio = ctk.CTkLabel(ap, text="", wraplength=360, justify="left",
                                      font=ctk.CTkFont("Segoe UI", 11), text_color=C_DIM)
        self.lbl_audio.pack(anchor="w", padx=12)
        self.sw_audio = ctk.CTkSwitch(ap, text="Fon səsi aktiv", progress_color=C_GREEN,
                                      command=self._apply_audio)
        self.sw_audio.select()
        self.sw_audio.pack(anchor="w", padx=12, pady=(6, 2))
        self.sw_adapt = ctk.CTkSwitch(ap, text="Adaptiv rejim (CLI-yə görə)", progress_color=C_CYAN,
                                      command=self._apply_audio)
        self.sw_adapt.pack(anchor="w", padx=12, pady=2)
        self.opt_beat = ctk.CTkOptionMenu(ap, values=list(BEAT_PRESETS), fg_color=C_PANEL2,
                                          button_color=C_BORDER, command=lambda _v: self._apply_audio())
        self.opt_beat.set("Alfa 10 Hz - sakit fokus")
        self.opt_beat.pack(fill="x", padx=12, pady=4)
        self.sl: dict[str, ctk.CTkSlider] = {}
        for key, cap, lo, hi, init in [("master", "Ümumi səs", 0, 1, 0.5),
                                       ("beat", "Binaural səviyyəsi", 0, 1, 0.45),
                                       ("noise", "Brown noise", 0, 1, 0.30),
                                       ("carrier", "Daşıyıcı tezlik (Hz)", 100, 400, 200)]:
            ctk.CTkLabel(ap, text=cap, font=ctk.CTkFont("Segoe UI", 11), text_color=C_DIM
                         ).pack(anchor="w", padx=12, pady=(4, 0))
            s = ctk.CTkSlider(ap, from_=lo, to=hi, command=lambda _v: self._apply_audio(),
                              progress_color=C_AMBER)
            s.set(init)
            s.pack(fill="x", padx=12)
            self.sl[key] = s
        self.lbl_beat = ctk.CTkLabel(ap, text="", font=ctk.CTkFont("Consolas", 11), text_color=C_TEXT)
        self.lbl_beat.pack(anchor="w", padx=12, pady=(6, 10))

    # =========================================================== kamera/metrik
    def _loop_camera(self) -> None:
        frame = self.bio.get_frame()
        if frame is not None:
            img = Image.fromarray(frame)
            self._cam_img = ctk.CTkImage(light_image=img, dark_image=img, size=(380, 285))
            self.lbl_cam.configure(image=self._cam_img, text="")
        self.after(50, self._loop_camera)

    def _loop_metrics(self) -> None:
        m = self.bio.get_metrics()
        v = self.val
        v["status"].configure(text=m.status, text_color=C_GREEN if m.face_found else C_AMBER)
        v["iris_l"].configure(text=f"{m.iris_l[0]:.3f}, {m.iris_l[1]:.3f}")
        v["iris_r"].configure(text=f"{m.iris_r[0]:.3f}, {m.iris_r[1]:.3f}")
        v["blink"].configure(text=f"{m.blink_rate:.1f}  (Σ{m.blink_count})")
        v["ear"].configure(text=f"{m.ear:.3f}")
        v["yawn"].configure(text=f"{m.yawn_count}" + ("  ● ƏSNƏYİR" if m.yawning else ""),
                            text_color=C_RED if m.yawning else C_TEXT)
        v["head"].configure(text=f"{m.roll:+.0f}° / {m.pitch:+.0f}° / {m.yaw:+.0f}°")
        v["pulse"].configure(text=f"{self._hr_now}" if self._hr_now else "—")
        v["psrc"].configure(text=self._hr_src)
        v["fps"].configure(text=f"{m.fps:.0f}")
        self.pb_cal.set(m.calib_progress)
        self.lbl_cal.configure(text=m.calib_msg)
        self.btn_cal.configure(state="disabled" if m.calibrating else "normal")
        self.lbl_clock.configure(text=time.strftime("%H:%M:%S", time.gmtime(time.time() - self.session.t0)))
        self.after(250, self._loop_metrics)

    def _start_calibration(self) -> None:
        self.bio.start_calibration()

    # ============================================================== BLE
    def _ble_scan(self) -> None:
        self.ble.scan()

    def _ble_connect(self) -> None:
        label = self.opt_ble.get()
        if label in self.ble.devices:
            self.ble.connect(label)
            self.session.ble_used = True

    def _loop_ble(self) -> None:
        self.lbl_ble.configure(text=self.ble.status)
        if self.ble.devices != self._last_ble_devices:
            self._last_ble_devices = dict(self.ble.devices)
            vals = list(self.ble.devices) or ["(cihaz yoxdur)"]
            self.opt_ble.configure(values=vals)
            self.opt_ble.set(vals[0])
        self.after(500, self._loop_ble)

    # ===================================================== saniyəlik dövr
    def _effective_hr(self, m):
        hr = self.ble.get_hr()
        if hr:
            return hr, "BLE saat"
        if m.rppg_bpm:
            return round(m.rppg_bpm), f"rPPG (keyfiyyət {m.rppg_quality:.2f})"
        return None, "—"

    def _loop_second(self) -> None:
        m = self.bio.get_metrics()
        self._hr_now, self._hr_src = self._effective_hr(m)
        cli = self.cog.update(m, self.bio.baseline, self._hr_now, self.session.recent_performance())
        self.cli_hist.append(cli)
        p = self.eeg.power()
        self.session.add_timeline({
            "t_s": round(time.time() - self.session.t0, 1), "face_found": int(m.face_found),
            "cli": round(cli, 1), "hr": self._hr_now, "hr_source": self._hr_src.split(" (")[0],
            "blink_rate": round(m.blink_rate, 1), "blink_count": m.blink_count,
            "ear": round(m.ear, 3), "mar": round(m.mar, 3), "yawns": m.yawn_count,
            "roll": round(m.roll, 1), "pitch": round(m.pitch, 1), "yaw": round(m.yaw, 1),
            "alpha": p["Alfa"], "beta": p["Beta"], "theta": p["Teta"],
        })
        if self.sw_adapt.get():
            self._adaptive_audio(cli, m)
        self.after(1000, self._loop_second)

    # ============================================================ audio
    def _adaptive_audio(self, cli: float, m) -> None:
        if cli >= 65:
            beat, why = 8.0, "yüksək yük → sakitləşdirici Alfa/Teta"
        elif cli >= 35 and m.recent_yawns < 2:
            beat, why = 10.0, "orta yük → Alfa fokus"
        else:
            beat, why = 16.0, "aşağı oyaqlıq → Beta stimulyasiya"
        noise = 0.15 + 0.35 * cli / 100.0
        self.audio.set_params(beat_target=beat, noise_vol=noise)
        self.sl["noise"].set(noise)
        self.lbl_beat.configure(text=f"Adaptiv: {beat:.0f} Hz | {why}")

    def _apply_audio(self) -> None:
        beat = BEAT_PRESETS.get(self.opt_beat.get(), 10.0)
        kw = dict(bg_enabled=bool(self.sw_audio.get()), master=float(self.sl["master"].get()),
                  beat_vol=float(self.sl["beat"].get()), carrier=float(self.sl["carrier"].get()))
        if not self.sw_adapt.get():
            kw.update(beat_target=beat, noise_vol=float(self.sl["noise"].get()))
            self.lbl_beat.configure(
                text=f"Sol: {kw['carrier'] - beat / 2:.1f} Hz | Sağ: {kw['carrier'] + beat / 2:.1f} Hz "
                     f"→ {beat:.1f} Hz beat")
        self.audio.set_params(**kw)

    def _refresh_audio_status(self) -> None:
        if self.audio.available:
            self.lbl_audio.configure(text="🎧 Stereo qulaqlıq taxın! Binaural beats yalnız qulaqlıqla işləyir.",
                                     text_color=C_GREEN)
        else:
            self.lbl_audio.configure(text=f"Audio mövcud deyil: {self.audio.error[:90]}", text_color=C_RED)

    # ========================================================= EEG / plot
    def _loop_eeg(self) -> None:
        now = time.perf_counter()
        self.eeg.step(now - self._last_eeg, self.cog.cli)
        self._last_eeg = now
        self.after(120, self._loop_eeg)

    def _loop_plot(self) -> None:
        cli = self.cog.cli
        h = list(self.cli_hist)
        if h:
            self.ln_cli.set_data(list(range(-len(h) + 1, 1)), h)
        color = C_GREEN if cli < 33 else (C_AMBER if cli < 66 else C_RED)
        self.ln_cli.set_color(color)
        self.lbl_cli.configure(text=f"CLI {cli:4.1f}", text_color=color)
        for band, (ln, off) in self.eeg_lines.items():
            y = np_array(self.eeg.buf[band]) + off
            ln.set_data(self.eeg.x[-len(y):], y)
        p = self.eeg.power()
        self.txt_pow.set_text(f"θ {p['Teta']:.2f}  α {p['Alfa']:.2f}  β {p['Beta']:.2f}")
        self.mpl.draw_idle()
        self.after(250, self._loop_plot)

    # ========================================================== tapşırıqlar
    def _on_task_select(self, name: str) -> None:
        cls = dict(TASKS)[name]
        self.lbl_instr.configure(text=cls.instruction)

    def _draw_idle_canvas(self) -> None:
        self.canvas.delete("all")
        self.canvas.update_idletasks()
        w, h = max(300, self.canvas.winfo_width()), max(240, self.canvas.winfo_height())
        self.canvas.create_text(w / 2, h / 2 - 10, text="Tapşırıq seçin və ▶ Başlat düyməsinə basın",
                                fill=C_DIM, font=("Segoe UI", 15))

    def _start_task(self) -> None:
        if self.task and self.task.running:
            return
        cls = dict(TASKS)[self.opt_task.get()]
        self.task = cls(self.ctx)
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.opt_task.configure(state="disabled")
        self.canvas.focus_set()
        self.task.start()

    def _stop_task(self) -> None:
        if self.task and self.task.running:
            self.task.stop(completed=False)

    def _on_task_finished(self, task, completed: bool) -> None:
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.opt_task.configure(state="normal")
        self._refresh_stats()
        self._set_status("Tapşırıq tamamlandı ✔" if completed else "Tapşırıq dayandırıldı")

    def _set_status(self, text: str) -> None:
        self.lbl_status.configure(text=text)

    def _refresh_stats(self) -> None:
        lines = [f"{'Tapşırıq':<36}{'N':>4}{'Səhv%':>8}{'Orta RT':>10}{'SD':>8}"]
        for name in self.session.task_names():
            s = self.session.stats(name)
            rt = f"{s['mean_rt']:.0f} ms" if s["mean_rt"] is not None else "—"
            sd = f"{s['sd_rt']:.0f}" if s["sd_rt"] is not None else "—"
            lines.append(f"{name[:35]:<36}{s['n']:>4}{s['error_pct']:>8.1f}{rt:>10}{sd:>8}")
        tot = self.session.stats(None)
        lines.append("-" * 66)
        lines.append(f"{'ÜMUMİ':<36}{tot['n']:>4}{tot['error_pct']:>8.1f}"
                     f"{(str(round(tot['mean_rt'])) + ' ms') if tot['mean_rt'] is not None else '—':>10}")
        self.txt_stats.configure(state="normal")
        self.txt_stats.delete("1.0", "end")
        self.txt_stats.insert("end", "\n".join(lines))
        self.txt_stats.configure(state="disabled")

    # ================================================================ girişlər
    def _on_key(self, e) -> None:
        if self.task and self.task.running:
            self.task.on_key(e.keysym)

    def _on_key_release(self, e) -> None:
        if self.task and self.task.running:
            self.task.on_key_release(e.keysym)

    def _on_canvas_click(self, e) -> None:
        self.canvas.focus_set()
        if self.task and self.task.running:
            self.task.on_click(e.x, e.y)

    # ================================================================ hesabat
    def _ble_info(self) -> str:
        if self.ble.connected:
            return f"qoşulu: {self.ble.device_label}"
        return f"istifadə olundu (indi ayrılıb): {self.ble.device_label}" if self.session.ble_used else ""

    def _write_report(self) -> str:
        path = os.path.join(os.getcwd(), "session_report.csv")
        return write_report(self.session, path, self.bio.baseline, self._ble_info())

    def _finish_session(self) -> None:
        self._stop_task()
        try:
            path = self._write_report()
            messagebox.showinfo("Hesabat yazıldı", f"Sessiya statistikaları saxlanıldı:\n{path}")
        except Exception as exc:
            messagebox.showerror("Xəta", f"Hesabat yazıla bilmədi:\n{exc}")

    def _on_close(self) -> None:
        self._stop_task()
        if self.session.records or len(self.session.timeline) > 10:
            ans = messagebox.askyesnocancel("Çıxış", "Çıxmazdan əvvəl session_report.csv yazılsın?")
            if ans is None:
                return
            if ans:
                try:
                    self._write_report()
                except Exception as exc:
                    messagebox.showerror("Xəta", str(exc))
        try:
            self.bio.stop()
            self.audio.stop()
            self.ble.shutdown()
        finally:
            self.destroy()


def np_array(dq):
    import numpy as np
    return np.fromiter(dq, dtype=float, count=len(dq))


if __name__ == "__main__":
    App().mainloop()

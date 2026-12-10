"""
Kamera + MediaPipe FaceMesh (refine_landmarks=True) əsaslı biometrik mühərrik.

Ölçülənlər:
  * İris (göz bəbəyi) mərkəzi koordinatları  - landmark 468 / 473
  * Göz qırpma tezliyi (EAR - Eye Aspect Ratio)
  * Əsnəmə (MAR - Mouth Aspect Ratio, ≥1 san davam edən açıq ağız)
  * Başın əyilmə bucağı: roll (göz xətti), pitch/yaw (solvePnP)
  * Sadələşdirilmiş rPPG: alın bölgəsindəki yaşıl kanal ortası -> FFT -> nəbz (BPM)
  * Baxış vektoru (iris/göz nisbəti) - 'Gözlə Hədəf Tutma' testi üçün
  * 30 saniyəlik kalibrləmə (fərdi baza dəyərlər)

Bütün işlər ayrıca thread-də gedir; GUI yalnız get_metrics() / get_frame() çağırır.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

try:
    import mediapipe as mp
    _MP_ERR = ""
except Exception as exc:  # mediapipe quraşdırılmayıb
    mp = None
    _MP_ERR = str(exc)

# ---- MediaPipe landmark indeksləri ----
R_EYE = [33, 160, 158, 133, 153, 144]     # p1..p6 (subyektin sağ gözü, şəkildə solda)
L_EYE = [362, 385, 387, 263, 373, 380]
IRIS_R, IRIS_L = 468, 473
MOUTH_UP, MOUTH_DN, MOUTH_L, MOUTH_R = 13, 14, 78, 308
PNP_IDX = [1, 152, 33, 263, 61, 291]       # burun, çənə, göz küncləri, ağız küncləri
# y aşağı, z kameradan uzaqlaşan istiqamət (mm, ümumi model)
PNP_MODEL = np.array([
    (0.0, 0.0, 0.0),
    (0.0, 63.6, 12.5),
    (-43.3, -32.7, 26.0),
    (43.3, -32.7, 26.0),
    (-28.9, 28.9, 24.1),
    (28.9, 28.9, 24.1),
], dtype=np.float64)

CALIB_SECONDS = 30.0
YAWN_MAR = 0.60
YAWN_SECONDS = 1.0


@dataclass
class BioMetrics:
    camera_ok: bool = False
    face_found: bool = False
    status: str = "Kamera başladılmayıb"
    fps: float = 0.0
    iris_l: tuple = (0.0, 0.0)
    iris_r: tuple = (0.0, 0.0)
    gaze_raw: tuple | None = None
    ear: float = 0.0
    blink_count: int = 0
    blink_rate: float = 0.0
    mar: float = 0.0
    yawning: bool = False
    yawn_count: int = 0
    recent_yawns: int = 0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    rppg_bpm: float | None = None
    rppg_quality: float = 0.0
    calibrating: bool = False
    calib_progress: float = 0.0
    calibrated: bool = False
    calib_msg: str = "Kalibrləmə edilməyib"


def _d(a, b) -> float:
    return float(np.linalg.norm(a - b))


def _ear(p, idx) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    return (_d(p2, p6) + _d(p3, p5)) / (2.0 * _d(p1, p4) + 1e-9)


class BiometricsEngine:
    def __init__(self, cam_index: int = 0) -> None:
        self.cam_index = cam_index
        self._lock = threading.Lock()
        self._m = BioMetrics()
        self._frame = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        self.baseline: dict = {}
        self.ear_thresh = 0.21
        self._calib: dict | None = None

        # blink
        self._closed_frames = 0
        self._blink_ts: deque = deque(maxlen=400)
        self._blink_total = 0
        self._t_face0: float | None = None
        # yawn
        self._yawn_t0: float | None = None
        self._yawn_counted = False
        self._yawn_total = 0
        self._yawn_ts: deque = deque(maxlen=100)
        # smoothing
        self._ang = np.zeros(3)
        self._fps = 0.0
        self._last = time.perf_counter()
        # rPPG
        self._ppg: deque = deque(maxlen=900)
        self._last_bpm_t = 0.0
        self._bpm: float | None = None
        self._bpm_q = 0.0

    # ------------------------------------------------------------ yaşam dövrü
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def get_metrics(self) -> BioMetrics:
        with self._lock:
            return replace(self._m)

    def get_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def start_calibration(self) -> None:
        with self._lock:
            if not self._m.camera_ok:
                self._m.calib_msg = "Kamera yoxdur - kalibrləmə mümkün deyil"
                return
            self._calib = {"t0": time.perf_counter(), "ear": [], "mar": [], "roll": [],
                           "pitch": [], "yaw": [], "bpm": [], "blinks0": self._blink_total,
                           "n": 0}
            self._m.calibrating = True
            self._m.calib_progress = 0.0
            self._m.calib_msg = "Kalibrləmə gedir: rahat oturun, kameraya baxın (30 san)"

    # ---------------------------------------------------------------- əsas dövr
    def _set_status(self, text: str, cam_ok: bool = False) -> None:
        with self._lock:
            self._m.status = text
            self._m.camera_ok = cam_ok

    def _run(self) -> None:
        if mp is None:
            self._set_status(f"MediaPipe yoxdur: {_MP_ERR[:60]}")
            return
        try:
            cap = cv2.VideoCapture(self.cam_index)
            if not cap.isOpened():
                self._set_status("Kamera tapılmadı (digər funksiyalar işləyir)")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        except Exception as exc:
            self._set_status(f"Kamera/MediaPipe xətası: {str(exc)[:50]}")
            return

        self._set_status("Kamera aktivdir", True)
        fails = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 60:
                    self._set_status("Kamera siqnalı itdi", False)
                time.sleep(0.03)
                continue
            fails = 0
            frame = cv2.flip(frame, 1)          # güzgü görüntüsü: sağ = ekranın sağı
            now = time.perf_counter()
            dt = now - self._last
            self._last = now
            if dt > 0:
                self._fps += (1.0 / dt - self._fps) * 0.1
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    self._on_face(frame, res.multi_face_landmarks[0], now)
                else:
                    self._on_no_face(now)
            except Exception as exc:  # tək kadr xətası proqramı dayandırmasın
                self._set_status(f"Emal xətası: {str(exc)[:40]}", True)
            with self._lock:
                self._frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._m.fps = self._fps
        cap.release()
        try:
            face_mesh.close()
        except Exception:
            pass

    def _on_no_face(self, now: float) -> None:
        with self._lock:
            self._m.face_found = False
            self._m.gaze_raw = None
            self._m.status = "Üz tapılmadı"
            self._m.camera_ok = True
        self._closed_frames = 0
        self._yawn_t0 = None
        self._finish_calib_if_due(now)

    # -------------------------------------------------------------- üz emalı
    def _on_face(self, frame, landmarks, now: float) -> None:
        h, w = frame.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in landmarks.landmark], dtype=np.float64)
        if self._t_face0 is None:
            self._t_face0 = now

        # ---- iris + baxış ----
        ir, il = pts[IRIS_R], pts[IRIS_L]
        hr_r = (ir[0] - pts[33][0]) / (pts[133][0] - pts[33][0] + 1e-9)
        hr_l = (il[0] - pts[362][0]) / (pts[263][0] - pts[362][0] + 1e-9)
        vr_r = (ir[1] - pts[159][1]) / (pts[145][1] - pts[159][1] + 1e-9)
        vr_l = (il[1] - pts[386][1]) / (pts[374][1] - pts[386][1] + 1e-9)
        gaze = (float((hr_r + hr_l) / 2), float((vr_r + vr_l) / 2))

        # ---- EAR / blink ----
        ear = (_ear(pts, R_EYE) + _ear(pts, L_EYE)) / 2.0
        if ear < self.ear_thresh:
            self._closed_frames += 1
        else:
            if 2 <= self._closed_frames <= 25:
                self._blink_total += 1
                self._blink_ts.append(now)
            self._closed_frames = 0
        while self._blink_ts and now - self._blink_ts[0] > 60.0:
            self._blink_ts.popleft()
        elapsed = max(10.0, min(60.0, now - self._t_face0))
        blink_rate = len(self._blink_ts) / elapsed * 60.0

        # ---- MAR / əsnəmə ----
        mar = _d(pts[MOUTH_UP], pts[MOUTH_DN]) / (_d(pts[MOUTH_L], pts[MOUTH_R]) + 1e-9)
        yawning = False
        if mar > YAWN_MAR:
            if self._yawn_t0 is None:
                self._yawn_t0 = now
            if now - self._yawn_t0 >= YAWN_SECONDS:
                yawning = True
                if not self._yawn_counted:
                    self._yawn_counted = True
                    self._yawn_total += 1
                    self._yawn_ts.append(now)
        elif mar < 0.45:
            self._yawn_t0 = None
            self._yawn_counted = False
        while self._yawn_ts and now - self._yawn_ts[0] > 300.0:
            self._yawn_ts.popleft()

        # ---- baş pozası ----
        roll = math.degrees(math.atan2(pts[263][1] - pts[33][1], pts[263][0] - pts[33][0]))
        pitch = yaw = 0.0
        try:
            cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
            img_pts = np.array([pts[i] for i in PNP_IDX], dtype=np.float64)
            okp, rvec, _ = cv2.solvePnP(PNP_MODEL, img_pts, cam, np.zeros((4, 1)),
                                        flags=cv2.SOLVEPNP_ITERATIVE)
            if okp:
                rmat, _ = cv2.Rodrigues(rvec)
                ang = cv2.RQDecomp3x3(rmat)[0]
                pitch, yaw = float(ang[0]), float(ang[1])
                for _ in range(2):
                    pitch = pitch - 360 if pitch > 180 else pitch
                pitch = pitch - 180 if pitch > 90 else (pitch + 180 if pitch < -90 else pitch)
        except Exception:
            pass
        self._ang = self._ang * 0.7 + np.array([roll, pitch, yaw]) * 0.3

        # ---- rPPG (alın) ----
        self._rppg_sample(frame, pts, now)

        # ---- kalibrləmə ----
        if self._calib is not None:
            c = self._calib
            c["ear"].append(ear)
            c["mar"].append(mar)
            c["roll"].append(float(self._ang[0]))
            c["pitch"].append(float(self._ang[1]))
            c["yaw"].append(float(self._ang[2]))
            if self._bpm:
                c["bpm"].append(self._bpm)
            c["n"] += 1

        # ---- vizual qat ----
        self._draw(frame, pts, ir, il)

        with self._lock:
            m = self._m
            m.camera_ok = True
            m.face_found = True
            m.status = "Üz izlənir ✔"
            m.iris_r = (float(ir[0] / w), float(ir[1] / h))
            m.iris_l = (float(il[0] / w), float(il[1] / h))
            m.gaze_raw = gaze
            m.ear = float(ear)
            m.blink_count = self._blink_total
            m.blink_rate = float(blink_rate)
            m.mar = float(mar)
            m.yawning = yawning
            m.yawn_count = self._yawn_total
            m.recent_yawns = len(self._yawn_ts)
            m.roll, m.pitch, m.yaw = (float(self._ang[0]), float(self._ang[1]), float(self._ang[2]))
            m.rppg_bpm = self._bpm
            m.rppg_quality = self._bpm_q
        self._finish_calib_if_due(now)

    # ------------------------------------------------------------------ rPPG
    def _rppg_sample(self, frame, pts, now: float) -> None:
        h, w = frame.shape[:2]
        top = pts[10][1]
        brow = min(pts[105][1], pts[334][1])
        H = brow - top
        if H < 12:
            return
        xc = pts[9][0]
        width = abs(pts[336][0] - pts[107][0])
        x1, x2 = int(max(0, xc - 0.4 * width)), int(min(w - 1, xc + 0.4 * width))
        y1, y2 = int(max(0, top + 0.2 * H)), int(min(h - 1, top + 0.85 * H))
        if x2 - x1 < 8 or y2 - y1 < 6:
            return
        roi = frame[y1:y2, x1:x2]
        self._roi = (x1, y1, x2, y2)
        self._ppg.append((now, float(roi[:, :, 1].mean())))   # BGR -> G
        if now - self._last_bpm_t >= 1.0:
            self._last_bpm_t = now
            self._estimate_bpm()

    def _estimate_bpm(self) -> None:
        if len(self._ppg) < 120:
            return
        arr = np.array(self._ppg, dtype=np.float64)
        t, g = arr[:, 0], arr[:, 1]
        t = t - t[0]
        if t[-1] < 8.0:
            return
        fs = 30.0
        tu = np.arange(0.0, t[-1], 1.0 / fs)
        sig = np.interp(tu, t, g)
        k = int(fs * 1.5)
        ma = np.convolve(sig, np.ones(k) / k, mode="same")
        sig = (sig - ma)[k:-k]
        if len(sig) < 100:
            return
        sig = sig * np.hanning(len(sig))
        nfft = 8192
        spec = np.abs(np.fft.rfft(sig, nfft)) ** 2
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        band = (freqs >= 0.75) & (freqs <= 3.0)       # 45-180 BPM
        if not band.any():
            return
        fb, sb = freqs[band], spec[band]
        i = int(np.argmax(sb))
        quality = float(sb[(fb > fb[i] - 0.15) & (fb < fb[i] + 0.15)].sum() / (sb.sum() + 1e-12))
        bpm = float(fb[i] * 60.0)
        self._bpm_q = quality
        if quality > 0.18:
            self._bpm = bpm if self._bpm is None else 0.7 * self._bpm + 0.3 * bpm

    # --------------------------------------------------------------- kalibrləmə
    def _finish_calib_if_due(self, now: float) -> None:
        c = self._calib
        if c is None:
            return
        el = now - c["t0"]
        with self._lock:
            self._m.calib_progress = min(1.0, el / CALIB_SECONDS)
        if el < CALIB_SECONDS:
            return
        self._calib = None
        if c["n"] < 100:
            with self._lock:
                self._m.calibrating = False
                self._m.calib_msg = "Kalibrləmə uğursuz: üz kifayət qədər görünmədi"
            return
        ear_open = float(np.percentile(c["ear"], 75))
        self.ear_thresh = float(np.clip(0.75 * ear_open, 0.14, 0.28))
        blinks = self._blink_total - c["blinks0"]
        self.baseline = {
            "ear_open": round(ear_open, 3),
            "ear_thresh": round(self.ear_thresh, 3),
            "blink_rate": round(blinks / el * 60.0, 1),
            "mar": round(float(np.median(c["mar"])), 3),
            "roll": round(float(np.median(c["roll"])), 2),
            "pitch": round(float(np.median(c["pitch"])), 2),
            "yaw": round(float(np.median(c["yaw"])), 2),
            "bpm": round(float(np.median(c["bpm"])), 1) if c["bpm"] else None,
        }
        with self._lock:
            self._m.calibrating = False
            self._m.calibrated = True
            self._m.calib_progress = 1.0
            self._m.calib_msg = (f"Kalibrləmə tamam ✔  qırpma {self.baseline['blink_rate']}/dəq, "
                                 f"nəbz {self.baseline['bpm'] or '—'}")

    # ------------------------------------------------------------------ çəkmə
    def _draw(self, frame, pts, ir, il) -> None:
        for idx in (R_EYE + L_EYE):
            cv2.circle(frame, tuple(pts[idx].astype(int)), 1, (255, 200, 0), -1)
        for c, rr in ((ir, 469), (il, 474)):
            radius = max(2, int(_d(c, pts[rr])))
            cv2.circle(frame, tuple(c.astype(int)), radius, (255, 255, 0), 1)
            cv2.circle(frame, tuple(c.astype(int)), 2, (0, 255, 255), -1)
        roi = getattr(self, "_roi", None)
        if roi:
            cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (80, 255, 120), 1)

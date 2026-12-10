# Multimodal Neyro-Koqnitiv İzləmə və Adaptiv Audio Laboratoriyası

Python masaüstü proqramı (CustomTkinter · OpenCV · MediaPipe · bleak · numpy · sounddevice · Matplotlib).

## Quraşdırma

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Tələb olunan: Python 3.9–3.12, veb-kamera, stereo qulaqlıq (binaural beats üçün).
`mediapipe==0.10.14` `mp.solutions.face_mesh` API-si üçün pinlənib.
Linux-da `sudo apt install libportaudio2 python3-tk` lazım ola bilər.

## Fayllar

| Fayl | Təyinat |
|---|---|
| `main.py` | CustomTkinter GUI (3 sütun), Matplotlib qrafikləri, idarəetmə |
| `biometrics.py` | Kamera thread-i, iris, EAR/blink, MAR/əsnəmə, baş bucağı, rPPG, 30 san kalibrləmə |
| `ble_watch.py` | bleak ilə BLE Heart Rate (0x180D) saat dəstəyi |
| `tasks.py` | 6 neyro-koqnitiv tapşırıq |
| `audio_engine.py` | Binaural beats + Brown noise + Oddball tonları (stereo, real-vaxt) |
| `cognitive.py` | Koqnitiv Yük İndeksi (0-100) + simulyasiya olunmuş Alfa/Beta/Teta |
| `session.py`, `report.py` | Sessiya yaddaşı və `session_report.csv` |

## İstifadə

1. Proqramı açın, kameraya baxın, **30 saniyəlik Kalibrləmə** düyməsini basın.
2. İstəsəniz **Saat axtar → Qoş** (BLE nəbz saatı). Saat yoxdursa nəbz alından rPPG ilə hesablanır.
3. Menyudan tapşırığı seçib **Başlat** basın.
4. Sağ paneldə CLI və EEG simulyasiyasını izləyin, audio rejimini seçin (və ya *Adaptiv*).
5. **Sessiyanı bitir** (və ya pəncərəni bağlayanda) `session_report.csv` yazılır.

## Qeydlər

* Koqnitiv Yük İndeksi və EEG dalğaları tibbi ölçmə deyil - evristik/simulyasiyadır.
* rPPG yaxşı işıqda, baş sabit olanda daha dəqiqdir (tipik xəta ±5–10 BPM).
* Gaze testi üçün başınızı sabit saxlayın; `R` düyməsi kalibrləməni təkrarlayır.
* Oddball zamanı fon səs ~25%-ə endirilir, sol/sağ kanallar ayrı hesablanır, ton hər iki qulağa eyni verilir.

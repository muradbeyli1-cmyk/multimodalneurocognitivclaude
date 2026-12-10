import { useEffect, useMemo, useRef, useState } from "react";

const rawFiles = import.meta.glob("../neuro_lab/*.{py,txt,md}", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

const ORDER = [
  "main.py",
  "biometrics.py",
  "tasks.py",
  "audio_engine.py",
  "ble_watch.py",
  "cognitive.py",
  "session.py",
  "report.py",
  "requirements.txt",
  "README.md",
];

const FILE_INFO: Record<string, string> = {
  "main.py": "CustomTkinter GUI · 3 sütun · Matplotlib",
  "biometrics.py": "OpenCV + MediaPipe · iris · EAR · MAR · rPPG",
  "tasks.py": "6 neyro-koqnitiv tapşırıq",
  "audio_engine.py": "Binaural beats · Brown noise · Oddball",
  "ble_watch.py": "bleak · BLE Heart Rate",
  "cognitive.py": "Koqnitiv Yük İndeksi · EEG simulyasiyası",
  "session.py": "Sessiya yaddaşı və statistika",
  "report.py": "session_report.csv",
  "requirements.txt": "Asılılıqlar",
  "README.md": "Quraşdırma və istifadə",
};

const TASKS = [
  { k: "a", t: "Gözlə Hədəf Tutma", s: "Gaze Control", d: "Siçansız - yalnız MediaPipe iris izləməsi. 5 nöqtəli afin kalibrləmə, yanan dairəyə 1 saniyə baxaraq hədəfi vur.", c: "from-cyan-500/20" },
  { k: "b", t: "Audial Oddball", s: "440 Hz / 880 Hz", d: "Standart 440 Hz tonlar arasında təsadüfi 880 Hz tonu eşidən kimi SPACE. Kanallar qarışmır, fon səs avtomatik azalır.", c: "from-violet-500/20" },
  { k: "c", t: "Anti-Sakkada", s: "Antisaccade", d: "Solda qıcıqlandırıcı fiqur çıxanda əks istiqamətə - sağ ox. Prosakkada səhvləri ayrıca qeyd olunur.", c: "from-rose-500/20" },
  { k: "d", t: "Flanker Diqqət", s: "<< > <<", d: "Beş oxdan yalnız mərkəzdəkinin istiqaməti. Uyğun / uyğunsuz sınaqlar və flanker effekti (ms) hesablanır.", c: "from-amber-500/20" },
  { k: "e", t: "İkili Tapşırıq", s: "Dual-Task", d: "Sol əl: A/D ilə tərs rəqqas (yellənən kürə) balansı. Sağ əl: siçanla yanan nöqtələr. 60 saniyə.", c: "from-emerald-500/20" },
  { k: "f", t: "Zaman Təxmini", s: "Time Estimation", d: "Obyekt maneənin arxasına girib gizlənir; digər tərəfdən çıxma anını zehni təxmin edib SPACE bas. Xəta ms və %.", c: "from-sky-500/20" },
];

const FEATURES = [
  ["Kamera + Biometrika", "Iris koordinatları, göz qırpma tezliyi (EAR), əsnəmə (MAR), baş bucağı (roll/pitch/yaw), alından sadələşdirilmiş rPPG nəbzi, 30 saniyəlik kalibrləmə."],
  ["BLE Saat (bleak)", "Standart Heart Rate Service (0x180D). Saat yoxdursa və ya bleak qurulmayıbsa proqram xəta vermir, rPPG-yə keçir."],
  ["Canlı Matplotlib", "Koqnitiv Yük İndeksi (0-100) və ona uyğun simulyasiya olunmuş Alfa / Beta / Teta dalğaları."],
  ["Real-vaxt audio", "Heç bir səs faylı yoxdur: numpy ilə binaural beats və brown noise sounddevice callback-də generasiya olunur."],
  ["Statistika", "Hər sınaq üçün reaksiya müddəti (ms), səhv faizi, orta/median/SD. Sessiya sonunda session_report.csv."],
  ["Adaptiv rejim", "Yük yüksəkdirsə 8 Hz sakitləşdirici, orta yükdə 10 Hz fokus, yorğunluqda 16 Hz beta beat; brown noise səviyyəsi də uyğunlaşır."],
];

function useAnimationTime() {
  const [t, setT] = useState(0);
  const raf = useRef(0);
  useEffect(() => {
    const start = performance.now();
    const loop = (now: number) => {
      setT((now - start) / 1000);
      raf.current = requestAnimationFrame(loop);
    };
    raf.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf.current);
  }, []);
  return t;
}

function EegDemo() {
  const [load, setLoad] = useState(35);
  const t = useAnimationTime();
  const L = load / 100;
  const amps = { Beta: 0.25 + 0.95 * L, Alfa: 1.15 - 0.85 * L, Teta: 0.35 + 0.65 * L };
  const bands = [
    { n: "Beta", f: 20, a: amps.Beta, c: "#f87171", y: 40 },
    { n: "Alfa", f: 10, a: amps.Alfa, c: "#34d399", y: 100 },
    { n: "Teta", f: 6, a: amps.Teta, c: "#a78bfa", y: 160 },
  ];
  const W = 520;
  const paths = bands.map((b) => {
    let d = "";
    for (let x = 0; x <= W; x += 3) {
      const tt = t - (W - x) / 100;
      const v = b.a * (0.75 * Math.sin(2 * Math.PI * b.f * tt) + 0.25 * Math.sin(2 * Math.PI * b.f * 1.37 * tt + 1));
      d += `${x === 0 ? "M" : "L"}${x},${(b.y - v * 20).toFixed(1)} `;
    }
    return d;
  });
  const col = load < 33 ? "text-emerald-400" : load < 66 ? "text-amber-400" : "text-rose-400";
  return (
    <div className="rounded-xl border border-slate-700/60 bg-slate-900/70 p-5">
      <div className="flex items-end justify-between">
        <div>
          <div className="font-mono text-xs uppercase tracking-widest text-slate-500">Canlı demo</div>
          <div className="text-sm text-slate-300">Koqnitiv yükü dəyişin - dalğalar necə dəyişir?</div>
        </div>
        <div className={`font-mono text-4xl font-bold ${col}`}>CLI {load}</div>
      </div>
      <svg viewBox={`0 0 ${W} 200`} className="mt-3 w-full rounded-lg bg-[#0a0f15]">
        {[40, 100, 160].map((y) => (
          <line key={y} x1="0" x2={W} y1={y} y2={y} stroke="#1a2432" strokeWidth="1" />
        ))}
        {bands.map((b, i) => (
          <g key={b.n}>
            <path d={paths[i]} fill="none" stroke={b.c} strokeWidth="1.3" />
            <text x="6" y={b.y - 24} fill={b.c} fontSize="10" fontFamily="monospace">
              {b.n} · {b.f} Hz · {(b.a * b.a).toFixed(2)}
            </text>
          </g>
        ))}
      </svg>
      <input
        type="range"
        min={0}
        max={100}
        value={load}
        onChange={(e) => setLoad(+e.target.value)}
        className="mt-3 w-full accent-cyan-400"
      />
    </div>
  );
}

function Mock() {
  const t = useAnimationTime();
  const dot = { x: 50 + 30 * Math.sin(t * 1.3), y: 50 + 20 * Math.cos(t * 0.9) };
  return (
    <div className="grid grid-cols-12 gap-2 rounded-xl border border-slate-700/60 bg-[#080c11] p-3 font-mono text-[10px] text-slate-400">
      <div className="col-span-3 space-y-2">
        <div className="relative aspect-[4/3] overflow-hidden rounded-md border border-slate-700 bg-slate-950">
          <div className="absolute left-1/2 top-1/2 h-16 w-12 -translate-x-1/2 -translate-y-1/2 rounded-[50%] border border-cyan-500/40" />
          <div className="absolute left-[38%] top-[44%] h-2 w-2 rounded-full border border-yellow-300" />
          <div className="absolute left-[56%] top-[44%] h-2 w-2 rounded-full border border-yellow-300" />
          <div className="absolute left-[44%] top-[22%] h-3 w-6 border border-green-400/70" />
        </div>
        {["Qırpma 16.2/dəq", "EAR 0.287", "Əsnəmə 0", "Nəbz 72 (rPPG)"].map((s) => (
          <div key={s} className="rounded bg-slate-900 px-2 py-1">{s}</div>
        ))}
        <div className="rounded bg-amber-900/50 px-2 py-1 text-amber-300">▶ 30 san Kalibrləmə</div>
      </div>
      <div className="col-span-6 space-y-2">
        <div className="flex gap-1">
          <div className="flex-1 rounded bg-slate-900 px-2 py-1">Flanker Diqqət Testi ▾</div>
          <div className="rounded bg-cyan-800 px-2 py-1 text-white">▶ Başlat</div>
        </div>
        <div className="relative aspect-[16/10] overflow-hidden rounded-md border border-slate-700 bg-[#05080c]">
          <div className="absolute inset-0 flex items-center justify-center text-3xl font-bold tracking-widest text-slate-200">
            &lt; &lt; &gt; &lt; &lt;
          </div>
          <div
            className="absolute h-3 w-3 rounded-full border-2 border-cyan-400"
            style={{ left: `${dot.x}%`, top: `${dot.y}%` }}
          />
        </div>
        <div className="rounded bg-slate-900 px-2 py-2 text-emerald-400">
          Flanker: 14/48 · düzgün: 13 &nbsp; Orta RT 512 ms · Səhv 6.3%
        </div>
      </div>
      <div className="col-span-3 space-y-2">
        <div className="rounded bg-slate-900 p-2">
          <div className="text-2xl font-bold text-emerald-400">CLI 31.4</div>
          <svg viewBox="0 0 100 40" className="mt-1 w-full">
            <polyline
              fill="none"
              stroke="#22d3ee"
              strokeWidth="1.5"
              points={Array.from({ length: 40 }, (_, i) => `${i * 2.5},${30 - 10 * Math.sin(i / 5 + t) - i / 8}`).join(" ")}
            />
          </svg>
        </div>
        <div className="rounded bg-slate-900 p-2">
          <svg viewBox="0 0 100 50" className="w-full">
            {[["#f87171", 10, 3], ["#34d399", 25, 1.4], ["#a78bfa", 40, 1.8]].map(([c, y, f]) => (
              <polyline
                key={c as string}
                fill="none"
                stroke={c as string}
                strokeWidth="1"
                points={Array.from({ length: 50 }, (_, i) => `${i * 2},${(y as number) + 4 * Math.sin(i / (f as number) / 2 + t * 3)}`).join(" ")}
              />
            ))}
          </svg>
        </div>
        <div className="rounded bg-slate-900 px-2 py-1">🎧 10 Hz · L 195 / R 205</div>
        <div className="rounded bg-slate-900 px-2 py-1">Brown noise ▬▬▬▭▭</div>
      </div>
    </div>
  );
}

function download(name: string, content: string) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

export default function App() {
  const files = useMemo(() => {
    const m: Record<string, string> = {};
    for (const [p, c] of Object.entries(rawFiles)) m[p.split("/").pop()!] = c;
    return m;
  }, []);
  const names = ORDER.filter((n) => files[n] !== undefined);
  const [active, setActive] = useState(names[0]);
  const [copied, setCopied] = useState(false);
  const code = files[active] ?? "";
  const totalLines = names.reduce((s, n) => s + files[n].split("\n").length, 0);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* ignore */
    }
  };

  return (
    <div className="min-h-screen bg-[#070a0f] text-slate-200" style={{ fontFamily: "Inter, system-ui, sans-serif" }}>
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_20%_0%,rgba(34,211,238,0.10),transparent_45%),radial-gradient(circle_at_90%_20%,rgba(167,139,250,0.08),transparent_40%)]" />
      <div className="relative mx-auto max-w-6xl px-5 pb-24">
        {/* HERO */}
        <header className="pt-14 pb-10">
          <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 font-mono text-xs text-cyan-300">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" /> PYTHON MASAÜSTÜ PROQRAMI · {names.length} FAYL · {totalLines.toLocaleString()} SƏTİR
          </div>
          <h1 className="mt-5 text-4xl font-bold leading-tight tracking-tight sm:text-5xl">
            Multimodal <span className="text-cyan-400">Neyro-Koqnitiv</span> İzləmə
            <br className="hidden sm:block" /> və Adaptiv Audio Laboratoriyası
          </h1>
          <p className="mt-5 max-w-3xl text-lg text-slate-400">
            Kamera ilə iris, göz qırpma, əsnəmə, baş bucağı və rPPG nəbzi; 6 koqnitiv tapşırıq; canlı Koqnitiv Yük
            İndeksi və EEG simulyasiyası; səs faylı olmadan real-vaxt binaural beats + brown noise; CSV hesabat.
          </p>
          <div className="mt-6 flex flex-wrap gap-2 font-mono text-xs">
            {["CustomTkinter", "OpenCV", "MediaPipe", "bleak", "numpy", "sounddevice", "Matplotlib"].map((b) => (
              <span key={b} className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300">{b}</span>
            ))}
          </div>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#kod" className="rounded-lg bg-cyan-500 px-5 py-2.5 font-semibold text-slate-950 transition hover:bg-cyan-400">Mənbə koduna bax</a>
            <a href="#qur" className="rounded-lg border border-slate-700 px-5 py-2.5 font-semibold text-slate-200 transition hover:border-slate-500">Quraşdırma</a>
          </div>
          <p className="mt-5 max-w-3xl rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-200">
            Qeyd: CustomTkinter, kamera və audio cihazlara birbaşa çıxış tələb etdiyi üçün proqram brauzerdə yox,
            kompüterinizdə işləyir. Bu səhifə layihənin vizual xülasəsi və tam mənbə kodudur - faylları yükləyib
            <code className="mx-1 rounded bg-black/40 px-1.5">python main.py</code> ilə işə salın.
          </p>
        </header>

        {/* UI preview */}
        <section className="grid gap-6 lg:grid-cols-5">
          <div className="lg:col-span-3">
            <h2 className="mb-3 font-mono text-xs uppercase tracking-widest text-slate-500">İnterfeys · 3 sütun</h2>
            <Mock />
            <div className="mt-2 grid grid-cols-3 gap-2 text-center font-mono text-[11px] text-slate-500">
              <span>SOL: kamera + biometrika + BLE</span>
              <span>ORTA: tapşırıqlar</span>
              <span>SAĞ: qrafiklər + audio</span>
            </div>
          </div>
          <div className="lg:col-span-2">
            <h2 className="mb-3 font-mono text-xs uppercase tracking-widest text-slate-500">Koqnitiv yük → EEG</h2>
            <EegDemo />
          </div>
        </section>

        {/* Features */}
        <section className="mt-16">
          <h2 className="text-2xl font-bold">Əsas imkanlar</h2>
          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map(([t, d]) => (
              <div key={t} className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
                <div className="font-semibold text-cyan-300">{t}</div>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">{d}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Tasks */}
        <section className="mt-16">
          <h2 className="text-2xl font-bold">6 Neyro-Koqnitiv tapşırıq</h2>
          <p className="mt-1 text-slate-400">Hər tapşırıqda reaksiya müddəti (ms) və səhv faizi avtomatik hesablanır.</p>
          <div className="mt-6 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {TASKS.map((x) => (
              <div key={x.k} className={`rounded-xl border border-slate-800 bg-gradient-to-br ${x.c} to-transparent p-5`}>
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs text-slate-500">({x.k})</span>
                  <span className="font-mono text-xs text-slate-400">{x.s}</span>
                </div>
                <div className="mt-2 text-lg font-semibold">{x.t}</div>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">{x.d}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Audio */}
        <section className="mt-16 rounded-2xl border border-slate-800 bg-slate-900/40 p-6">
          <h2 className="text-2xl font-bold">Audio: kanallar qarışmır</h2>
          <div className="mt-4 grid gap-6 md:grid-cols-3 text-sm text-slate-400">
            <div><div className="font-mono text-cyan-300">Binaural</div>Sol qulaq f<sub>c</sub> − Δ/2, sağ qulaq f<sub>c</sub> + Δ/2. Daşıyıcı 100–400 Hz, beat 0.5–40 Hz.</div>
            <div><div className="font-mono text-cyan-300">Brown noise</div>Hər kanal üçün müstəqil ağ küyün sızan inteqralı (−6 dB/oktava), vektorlaşdırılmış.</div>
            <div><div className="font-mono text-cyan-300">Oddball rejimi</div>Fon ~25%-ə enir, 440/880 Hz ton hər iki kanala eyni verilir, sol/sağ massivlər arasında cross-feed yoxdur.</div>
          </div>
        </section>

        {/* Install */}
        <section id="qur" className="mt-16">
          <h2 className="text-2xl font-bold">Quraşdırma və işə salma</h2>
          <pre className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-black/50 p-5 font-mono text-sm leading-relaxed text-emerald-300">{`python -m venv .venv
.venv\\Scripts\\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py`}</pre>
          <ul className="mt-4 list-disc space-y-1 pl-6 text-sm text-slate-400">
            <li>Python 3.9–3.12, veb-kamera, stereo qulaqlıq (binaural effekt üçün).</li>
            <li>Kalibrləmə: sol paneldə <b>30 saniyəlik Kalibrləmə</b> - fərdi göz qırpma həddi, baza nəbz və baş vəziyyəti saxlanılır.</li>
            <li>Sessiya bitəndə (və ya pəncərə bağlananda) bütün statistika <code className="rounded bg-slate-800 px-1">session_report.csv</code> faylına yazılır.</li>
            <li>Kamera, audio və ya BLE saat olmadıqda proqram xəta vermir - mövcud funksiyalarla davam edir.</li>
          </ul>
        </section>

        {/* Code */}
        <section id="kod" className="mt-16">
          <h2 className="text-2xl font-bold">Tam mənbə kodu</h2>
          <div className="mt-5 overflow-hidden rounded-xl border border-slate-800 bg-[#0a0e14]">
            <div className="flex flex-wrap gap-1 border-b border-slate-800 bg-slate-900/60 p-2">
              {names.map((n) => (
                <button
                  key={n}
                  onClick={() => setActive(n)}
                  className={`rounded-md px-3 py-1.5 font-mono text-xs transition ${
                    n === active ? "bg-cyan-500/20 text-cyan-300" : "text-slate-400 hover:bg-slate-800"
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2 text-xs text-slate-500">
              <span>
                <span className="font-mono text-slate-300">{active}</span> · {FILE_INFO[active]} · {code.split("\n").length} sətir
              </span>
              <span className="flex gap-2">
                <button onClick={copy} className="rounded border border-slate-700 px-3 py-1 text-slate-300 hover:border-cyan-500">
                  {copied ? "Kopyalandı ✔" : "Kopyala"}
                </button>
                <button onClick={() => download(active, code)} className="rounded border border-slate-700 px-3 py-1 text-slate-300 hover:border-cyan-500">
                  Yüklə
                </button>
                <button
                  onClick={() => names.forEach((n, i) => setTimeout(() => download(n, files[n]), i * 250))}
                  className="rounded bg-cyan-500 px-3 py-1 font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  Hamısını yüklə
                </button>
              </span>
            </div>
            <pre className="max-h-[620px] overflow-auto p-4 font-mono text-[12.5px] leading-relaxed text-slate-300">
              <code>
                {code.split("\n").map((line, i) => (
                  <div key={i} className="flex">
                    <span className="mr-4 w-8 shrink-0 select-none text-right text-slate-600">{i + 1}</span>
                    <span className="whitespace-pre">{line || " "}</span>
                  </div>
                ))}
              </code>
            </pre>
          </div>
        </section>

        <footer className="mt-16 border-t border-slate-800 pt-6 text-xs text-slate-500">
          Koqnitiv Yük İndeksi və EEG dalğaları evristik/simulyasiyadır - tibbi diaqnostika vasitəsi deyil.
        </footer>
      </div>
    </div>
  );
}

import { useRef, useState } from "react";

const API_URL = "http://localhost:8000/predict";

const pretty = (s) => s.replace(/[_-]+/g, " ").trim();
const isHealthy = (s) => s.toLowerCase().includes("health");

function Ring({ value, color }) {
  const r = 70;
  const full = 2 * Math.PI * r;
  const offset = full * (1 - value);
  return (
    <svg viewBox="0 0 180 180" className="h-44 w-44 shrink-0 -rotate-90" aria-hidden="true">
      <circle cx="90" cy="90" r={r} fill="none" stroke="#e3e9d8" strokeWidth="14" />
      <circle
        key={value}
        className="ring-arc"
        cx="90"
        cy="90"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="14"
        strokeLinecap="round"
        strokeDasharray={full}
        strokeDashoffset={offset}
        style={{ "--ring-full": full }}
      />
    </svg>
  );
}

export default function App() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  const pick = (f) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Choose a JPG or PNG image.");
      return;
    }
    setError("");
    setResult(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const analyze = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch(API_URL, { method: "POST", body });
      if (!res.ok) throw new Error((await res.json()).detail || "Request failed");
      setResult(await res.json());
    } catch (e) {
      setError(
        e.message === "Failed to fetch"
          ? "Can't reach the model server. Start it with: uvicorn api:app --port 8000"
          : e.message
      );
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  };

  const healthy = result && isHealthy(result.label);
  const accent = healthy ? "#5e7f4b" : "#b5412f";

  return (
    <div className="mx-auto min-h-screen max-w-6xl px-5 py-8 sm:px-8 sm:py-12">
      <header className="flex items-center gap-3">
        <span className="grid h-9 w-9 place-items-center rounded-full bg-flesh">
          <span className="h-3.5 w-3.5 rounded-full bg-leaf" />
        </span>
        <span className="text-lg font-semibold tracking-tight">Guava Check</span>
      </header>

      <main className="mt-12 grid gap-10 lg:mt-16 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
        {/* Left: upload */}
        <section>
          <h1 className="text-3xl font-extrabold leading-[1.02] tracking-tight sm:text-6xl">
            Is your guava
            <br />
            healthy?
          </h1>
          <p className="mt-5 max-w-md text-lg leading-relaxed text-leaf/75">
            Upload a close-up photo of the fruit. The model names the disease, or confirms it&apos;s
            clear, in a few seconds.
          </p>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              pick(e.dataTransfer.files[0]);
            }}
            className={`mt-9 overflow-hidden rounded-[2rem] border-2 border-dashed transition-colors ${
              dragging ? "border-leaf bg-blush" : "border-leaf/25 bg-white/60"
            }`}
          >
            {preview ? (
              <img src={preview} alt="Selected guava" className="h-80 w-full object-cover" />
            ) : (
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="flex h-80 w-full flex-col items-center justify-center gap-3 px-6 text-center focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-leaf"
              >
                <span className="text-2xl font-bold">Drop a guava photo here</span>
                <span className="text-leaf/65">or click to browse. JPG and PNG work best.</span>
              </button>
            )}
          </div>

          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => pick(e.target.files[0])}
          />

          <div className="mt-5 flex flex-wrap gap-3">
            <button
              onClick={analyze}
              disabled={!file || loading}
              className="rounded-full bg-leaf px-7 py-3.5 font-semibold text-paper transition hover:bg-moss focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-leaf disabled:cursor-not-allowed disabled:opacity-35"
            >
              {loading ? "Analyzing…" : "Analyze image"}
            </button>
            {file && (
              <button
                onClick={reset}
                className="rounded-full border border-leaf/30 px-7 py-3.5 font-semibold transition hover:bg-blush focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-leaf"
              >
                Choose another
              </button>
            )}
          </div>

          {error && (
            <p role="alert" className="mt-4 rounded-2xl bg-blight/10 px-4 py-3 text-blight">
              {error}
            </p>
          )}
        </section>

        {/* Right: result */}
        <section
          aria-live="polite"
          className="rounded-[2rem] bg-blush p-7 sm:p-10 lg:self-start"
        >
          {!result ? (
            <div className="flex min-h-[22rem] flex-col justify-center">
              <h2 className="text-3xl font-bold leading-tight">
                {loading ? "Reading the image…" : "No diagnosis yet"}
              </h2>
              <p className="mt-3 max-w-xs text-leaf/70">
                {loading
                  ? "The model is comparing your photo against what it learned."
                  : "Add a photo and select Analyze image. Results appear here."}
              </p>
            </div>
          ) : (
            <div>
              <div className="flex flex-wrap items-center gap-7">
                <div className="relative">
                  <Ring value={result.confidence} color={accent} />
                  <div className="absolute inset-0 grid place-items-center">
                    <span className="text-4xl font-extrabold">
                      {(result.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
                <div className="min-w-0 flex-1">
                  <p className="text-leaf/70">{healthy ? "Looks like" : "Detected"}</p>
                  <h2
                    className="text-4xl font-extrabold capitalize leading-tight"
                    style={{ color: accent }}
                  >
                    {pretty(result.label)}
                  </h2>
                </div>
              </div>

              <h3 className="mt-9 text-lg font-bold">All classes</h3>
              <ul className="mt-3 space-y-3">
                {result.scores.map((s, i) => (
                  <li key={s.label}>
                    <div className="flex justify-between text-sm">
                      <span className={`capitalize ${i === 0 ? "font-bold" : ""}`}>
                        {pretty(s.label)}
                      </span>
                      <span className="tabular-nums">{(s.score * 100).toFixed(1)}%</span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded-full bg-white/70">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(s.score * 100, 0.5)}%`,
                          background: i === 0 ? accent : "#23402f55",
                        }}
                      />
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
# Web page for your legal case-search demo

Turns your command-line `legal_assistant.py` into a ChatGPT-style web page: a box
to type a situation, and a page that shows the similar cases and the AI
suggestions. Runs locally on your Mac, fully offline.

---

## What's in this folder

| File | What it is |
|------|-----------|
| `app.py`               | The web server (wraps your existing RAG pipeline) |
| `templates/index.html` | The chat-style web page (self-contained, no internet) |
| `requirements-web.txt` | One new package: Flask |

---

## Setup

Both files go **inside your existing `law_system` folder** — the one that already
has `embed_zh.py`, `law_embeddings.npy`, and `law_metadata.json` — because the
server reuses all of those.

```
law_system/
├── embed_zh.py            (you have this)
├── law_embeddings.npy     (you have this — 920K vectors)
├── law_metadata.json      (you have this)
├── app.py                 (NEW — put here)
└── templates/
    └── index.html         (NEW — put here, inside a "templates" folder)
```

Then, in your law_system virtual environment:

```bash
pip install flask
```

Open `app.py` and set `LLM_ID` to the **same value** you used in
`legal_assistant.py` (the Hugging Face id, or your local ModelScope path).

---

## Run it

```bash
python app.py
```

Wait for it to print `Model ready. Starting web server...` (loading the index +
model takes a minute), then open your browser to:

```
http://127.0.0.1:5000
```

Type a situation, press 发送 (or Ctrl/Cmd+Enter). You'll see:
1. **Similar cases in a few seconds** (retrieval is fast).
2. **AI suggestions after 5–7 minutes**, with a live timer so you know it's
   working — the same CPU generation time as your command line, just shown nicely.

---

## How it works

```
   Browser (index.html)                 Server (app.py)
   ─────────────────────                ───────────────────────────────
   type situation  ──POST /api/search──►  retrieve() → top-k cases      (fast)
   show cases      ◄────── JSON ────────
   show spinner    ──POST /api/suggest─►  retrieve() + Qwen2.5.generate (5-7 min)
   show answer     ◄────── JSON ────────
```

The key design point: your model and the 920K-vector index load **once** when the
server starts, then every request reuses them — so the web version avoids the
per-run reload your CLI did. The browser page talks to the server over simple
JSON; nothing leaves your machine.

Splitting into two requests (`/api/search` fast, `/api/suggest` slow) is what lets
the cases appear immediately instead of making you stare at a blank screen for
seven minutes.

---

## Notes & limits

- **Single-user local demo.** The Flask development server is meant for one user
  on your own machine — don't expose it to the internet as-is.
- **Memory:** the server holds the index + model in RAM the whole time. If it's
  tight, change `np.load("law_embeddings.npy")` to
  `np.load("law_embeddings.npy", mmap_mode="r")` in `app.py` — that reads vectors
  from disk instead of RAM (first query slightly slower, much less memory).
- **Still not legal advice.** The page shows the disclaimer, and the model is told
  to repeat it. Keep that framing.

---

## Nice next steps

1. **Streaming answers.** Right now you wait 5–7 min then see the whole reply. The
   ChatGPT feel comes from *streaming* tokens as they're generated
   (`TextIteratorStreamer` + server-sent events). It's a bigger change — ask me
   and I'll build it.
2. **Filters.** Add dropdowns for `案由` / `省` / `判决年份` that narrow the search
   before ranking (filter the metadata, then score only those rows).
3. **A faster model or box.** On your WSL2 / GPU machine, Qwen2.5-7B replies in
   seconds — same code, one-line `LLM_ID` change — and the wait problem disappears.

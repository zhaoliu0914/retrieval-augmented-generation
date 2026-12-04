# Homework grader — web page

Upload a photo of math homework, see it graded in the browser. Same shape as your
law-system web page: a small Flask server wraps the Qwen2-VL grading pipeline, and
the page lets the user upload an image and shows the marked results.

Runs locally on your Mac, offline.

---

## What's in this folder

| File | What it is |
|------|-----------|
| `app.py`               | Web server (loads the model once, grades uploads) |
| `templates/index.html` | Upload page + results table (self-contained) |

Needs the Qwen2-VL-2B model already downloaded (from the grader kit):
`export HF_ENDPOINT=https://hf-mirror.com && hf download Qwen/Qwen2-VL-2B-Instruct`.

---

## Setup

```bash
# reuse the venv where Qwen2-VL already runs
pip install flask
# put app.py and templates/index.html in a folder
python app.py
```

Wait for `Model ready. Starting web server...`, then open:

```
http://127.0.0.1:5001
```

(Port 5001, so it won't clash with your law system on 5000 — you can run both.)

---

## Using it

1. Click the box and choose a homework image (cropping to one section reads best).
2. You'll see a preview; click **批改**.
3. After a few minutes (CPU), you get a table: each 算式, the student's answer, and
   ✓ or ✗ with the correct answer — plus the score. A collapsible panel shows the
   raw text the model read, for checking.

---

## How it works

```
   browser: pick image ──POST /api/grade (multipart)──► server
                                                         │ Qwen2-VL reads the image
                                                         │ Python grades each line
   browser: show table ◄────────── JSON ────────────────┘
```

The model + processor load once when the server starts, so each upload just runs
inference — no reloading. Nothing leaves your machine.

---

## Notes & limits

- **Single-user local demo.** Flask's dev server, one grading at a time (it's
  CPU-bound anyway). Don't expose it to the internet as-is.
- **Small-model limits apply.** As you found, a 2B model on CPU occasionally
  misreads a digit or drops a cell — the page shows the raw reading and a reminder
  to human-check. For reliable grading, run a bigger VLM on your GPU box (same
  code, bigger `MODEL_ID`).
- **Speed:** a few minutes per image, shown with a live timer so it never looks
  frozen.

---

## Nice next steps

1. **Draw marks on the image.** Ask the model for each answer's position, then
   overlay ✓/✗ on the uploaded photo (canvas) instead of a table.
2. **Column mode.** Add a toggle that splits the image into columns server-side
   (the completeness trick) for users who upload a full grid.
3. **Batch upload.** Accept several images and show a class summary.

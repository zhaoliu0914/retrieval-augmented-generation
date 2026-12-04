# Handwriting homework grader (vision + grading)

Reads a photo of handwritten math homework and grades it. Two halves:
a **vision-language model** (Qwen2-VL-2B) reads the sheet into equation lines,
then **plain Python** computes each answer and marks it right or wrong.

Runs on your Mac, CPU, offline. It's the heaviest model you've run here — slow,
and recognition isn't perfect — but it works.

---

## What's in this folder

| File | What it is |
|------|-----------|
| `grade_homework.py`      | The whole pipeline: read image → grade → report |
| `requirements-vision.txt`| Notes (no new packages needed) |

---

## Setup

Reuse any of your existing venvs (the fine-tuning one is fine). **No new Python
packages** — `transformers 4.46.3` already has the Qwen2-VL code, and you have
Pillow.

Download the vision model once, via the **Hugging Face mirror** (no VPN):

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2-VL-2B-Instruct
```

That caches ~4.5 GB locally. After this, the script runs fully offline.

> Must be **Qwen2-VL** (version 2). Qwen2.5-VL and Qwen3-VL need a newer
> `transformers` than your Mac can install — Qwen2-VL is the one that fits.

---

## Run it

Put your homework image next to the script (or edit `IMAGE_PATH`), then:

```bash
python grade_homework.py
```

It prints two things:
1. **What the model read** — the raw equation lines. *Check this* — it's where
   any recognition mistakes show up.
2. **The grading** — each problem marked ✓ or ✗ (with the correct answer), and a
   final score.

**Expect it to be slow: 10–20 minutes** for one sheet on your CPU. The image
becomes hundreds of "visual tokens," which is a lot of work for a 2 GHz-era CPU.
Close other apps — the model needs several GB of RAM.

---

## How it works

```
   homework.png
       │  Qwen2-VL (a vision-language model: an LLM that can see)
       ▼
   "92-79=13", "70-51=20", ...        ← the hard half (recognition)
       │  Python: compute left side, compare to the handwritten answer
       ▼
   92-79=13 ✓ | 70-51=20 ✗ (=19) ...  ← the easy half (grading, 100% reliable)
```

The grader (`eval_expr`) evaluates the +/− expression itself — safely, no
`eval()` — so once the text is read correctly, the marking is never wrong. All
the uncertainty lives in the reading step.

---

## Honest limits

- **Recognition errors happen.** A small model on CPU will sometimes misread a
  handwritten digit, and then it grades the wrong number. That's why the script
  prints what it read — treat this as a **grading assistant that needs a glance**,
  not an automatic marker.
- **It's slow.** Fine for one sheet now and then; not for a stack of 100.
- **Both problems vanish on a GPU.** On your WSL2 box or a cloud GPU, a larger
  VLM (Qwen2-VL-7B, or the newer Qwen2.5-VL with an updated transformers) reads
  more accurately and finishes in seconds — same code shape, bigger `MODEL_ID`.

---

## Nice next steps

1. **Wire it into your web page.** Add an upload button to your law-system UI (or
   a new one), POST the image to a Flask endpoint, run this pipeline, and show the
   graded report — exactly like the case-search page, but for images.
2. **Batch mode.** Loop over a folder of images and write a CSV of scores.
3. **Better structure.** Ask the model to also output the row/column position, so
   you can show marks overlaid on the original image.

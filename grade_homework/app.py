"""
Web server for the homework grader.

Upload an image -> the server runs the Qwen2-VL + grading pipeline -> returns the
graded result as JSON. The model loads ONCE at startup and is reused per request.

Put this next to your grade_homework assets, then:
    python app.py   ->   open http://127.0.0.1:5001
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import re
import torch
from PIL import Image
from flask import Flask, request, jsonify, render_template
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MAX_SIDE = 1600

PROMPT = (
    "这是一张小学数学作业，题目排列成多列多行。"
    "请识别图中的每一道算式以及学生手写的答案，一道都不要遗漏。"
    "务必严格按照学生手写的内容转录答案，即使答案在数学上是错误的，也要原样记录，"
    "绝对不要自己计算或纠正答案。"
    "按“算式=学生答案”的格式输出，每题一行，不要输出任何其他文字。"
    "例如：76-38=114"
)

print("Loading Qwen2-VL-2B (CPU, float32)... this takes a minute.")
MODEL = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
MODEL.eval()
PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=1280 * 1280)
print("Model ready. Starting web server at http://127.0.0.1:5001")

app = Flask(__name__)


def normalize(s):
    return s.translate(str.maketrans("０１２３４５６７８９＝＋－×", "0123456789=+-*"))


def eval_expr(expr):
    nums = re.findall(r"\d+", expr)
    ops = re.findall(r"[+\-]", expr)
    if not nums:
        return None
    total = int(nums[0])
    for op, n in zip(ops, nums[1:]):
        total = total + int(n) if op == "+" else total - int(n)
    return total


def grade_image(pil_img):
    w, h = pil_img.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        pil_img = pil_img.resize((int(w * s), int(h * s)))

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = PROCESSOR.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = PROCESSOR(text=[text], images=[pil_img], return_tensors="pt")
    with torch.no_grad():
        out = MODEL.generate(**inputs, max_new_tokens=512, do_sample=False)
    reply = PROCESSOR.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    results, correct, wrong = [], 0, 0
    for line in reply.splitlines():
        line = normalize(line.strip())
        if "=" not in line:
            continue
        left, right = line.split("=", 1)
        student = re.findall(r"\d+", right)
        truth = eval_expr(left)
        if not student or truth is None:
            continue
        student = int(student[0])
        ok = (student == truth)
        results.append({"expr": left.strip(), "student": student, "truth": truth, "ok": ok})
        correct += ok
        wrong += (not ok)
    return reply, results, correct, wrong


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/grade", methods=["POST"])
def api_grade():
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400
    try:
        img = Image.open(request.files["image"].stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"cannot read image: {e}"}), 400

    reply, results, correct, wrong = grade_image(img)
    total = correct + wrong
    return jsonify({
        "raw": reply,
        "results": results,
        "correct": correct, "wrong": wrong, "total": total,
        "rate": round(correct / total * 100) if total else 0,
    })


if __name__ == "__main__":
    # Single-user local demo. One grading runs at a time (CPU-bound).
    app.run(host="127.0.0.1", port=5001, threaded=True)

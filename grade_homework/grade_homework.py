"""
Grade handwritten math homework from an image (single-pass, recommended for CPU).

Why single-pass: on a 2B model, the two failure modes trade off --
  * drop a cell  = SAFE failure (you see it's blank and check it by hand)
  * autocorrect  = DANGEROUS failure (a wrong answer shown as correct)
Single-pass keeps the model's reading CONSISTENT and faithful (no autocorrect),
at the cost of occasionally dropping a cell. For a grader, that's the safer trade.

The faithful-transcription prompt is doing the heavy lifting: it tells the model
to copy exactly what's written, even if wrong, and never to compute. The prompt
also nudges it to read every problem so fewer cells are dropped.

Run:  python grade_homework.py
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import re
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
IMAGE_PATH = "homework.png"
MAX_SIDE = 1600

PROMPT = (
    "这是一张小学数学作业，题目排列成多列多行。"
    "请识别图中的每一道算式以及学生手写的答案，一道都不要遗漏。"
    "务必严格按照学生手写的内容转录答案，即使答案在数学上是错误的，也要原样记录，"
    "绝对不要自己计算或纠正答案。"
    "按“算式=学生答案”的格式输出，每题一行，不要输出任何其他文字。"
    "例如：76-38=114"
)

img = Image.open(IMAGE_PATH).convert("RGB")
w, h = img.size
if max(w, h) > MAX_SIDE:
    s = MAX_SIDE / max(w, h)
    img = img.resize((int(w * s), int(h * s)))

print("Loading Qwen2-VL-2B (CPU, float32)...")
model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
model.eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=1280 * 1280)

messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[img], return_tensors="pt")

print("Reading the image... (a few minutes on CPU)")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
reply = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

print("\n=== What the model read (check this!) ===")
print(reply)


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


print("\n=== Grading ===")
correct = wrong = 0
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
    mark = "✓" if ok else f"✗  正确答案 = {truth}"
    print(f"  {left.strip()} = {student}    {mark}")
    correct += ok
    wrong += (not ok)

total = correct + wrong
print(f"\n结果：共 {total} 题，正确 {correct} 题，错误 {wrong} 题。")
if total:
    print(f"正确率：{correct / total * 100:.0f}%")
print("\n（提示：小模型偶尔会漏读或读错。）")

"""
Web server for the legal case-search demo.

Wraps your existing RAG pipeline (embed_zh.py + law_embeddings.npy +
law_metadata.json + Qwen2.5) in a small Flask server with two endpoints:

  POST /api/search   -> fast: returns similar cases (retrieval only)
  POST /api/suggest  -> slow: returns AI suggestions (runs the LLM, 5-7 min on CPU)

The model + index load ONCE at startup, then every request reuses them.

Put this file in your existing law_system folder (next to embed_zh.py and the
index files), then:  python app.py   ->  open http://127.0.0.1:5000
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import numpy as np
import torch
from flask import Flask, request, jsonify, render_template
from transformers import AutoModelForCausalLM, AutoTokenizer
from embed_zh import embed_texts          # reuses your existing embedder

# Use the SAME value you set in legal_assistant.py (HF id, or a ModelScope path).
LLM_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TOP_K = 3

# ---- Load the index + model once at startup ----
print("Loading case index (this holds ~920K vectors in memory)...")
EMBEDDINGS = np.load("law_embeddings.npy")          # add mmap_mode="r" if RAM is tight
with open("law_metadata.json", encoding="utf-8") as f:
    METADATAS = json.load(f)
print(f"  {len(METADATAS)} cases loaded.")

print("Loading Qwen2.5 (float32, CPU)...")
TOKENIZER = AutoTokenizer.from_pretrained(LLM_ID)
MODEL = AutoModelForCausalLM.from_pretrained(LLM_ID, torch_dtype=torch.float32)
MODEL.eval()
print("Model ready. Starting web server at http://127.0.0.1:5000")

app = Flask(__name__)


def retrieve(situation, k=TOP_K):
    q = embed_texts([situation], is_query=True)[0]
    scores = EMBEDDINGS @ q
    idx = scores.argsort()[::-1][:k]
    return [{**METADATAS[i], "_score": float(scores[i])} for i in idx]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/search", methods=["POST"])
def api_search():
    """Fast: return similar cases so the user sees results immediately."""
    situation = (request.json or {}).get("situation", "").strip()
    if not situation:
        return jsonify({"error": "empty"}), 400
    hits = retrieve(situation)
    cases = [{
        "标题": h.get("标题", ""), "案号": h.get("案号", ""),
        "法院": h.get("法院", ""), "案由": h.get("案由", ""),
        "判决结果": h.get("判决结果", ""), "score": round(h["_score"], 3),
    } for h in hits]
    return jsonify({"cases": cases})


@app.route("/api/suggest", methods=["POST"])
def api_suggest():
    """Slow: run the LLM to produce reference suggestions."""
    situation = (request.json or {}).get("situation", "").strip()
    if not situation:
        return jsonify({"error": "empty"}), 400

    hits = retrieve(situation)
    blocks = []
    for n, m in enumerate(hits, 1):
        blocks.append(
            f"案例{n}：{m.get('标题','')}\n案由：{m.get('案由','')}\n"
            f"判决结果：{m.get('判决结果','')}\n相关法条：{m.get('法条','')}\n"
            f"案情摘要：{m.get('摘要','')}"
        )
    context = "\n\n".join(blocks)

    system_prompt = (
        "你是一个法律信息检索助手。请根据下面检索到的相似判例，为用户的情况提供参考建议，"
        "并简要总结这些相似案例的要点和判决结果。只能依据提供的案例内容作答，不要编造法律条文或事实。"
        "请在回答开头声明：本回答仅供参考，不构成正式法律意见，具体问题请咨询专业律师。\n\n"
        f"检索到的相似判例：\n{context}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"我的情况：{situation}\n请给出参考建议，并介绍相似案例。"},
    ]
    inputs = TOKENIZER.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    with torch.no_grad():
        output = MODEL.generate(**inputs, max_new_tokens=128000, do_sample=False)
    reply = TOKENIZER.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return jsonify({"suggestions": reply})


if __name__ == "__main__":
    # threaded=True lets the fast /api/search respond even while nothing else runs.
    # This is a single-user local demo, not a public server.
    app.run(host="127.0.0.1", port=5000, threaded=True)

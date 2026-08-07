#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证文章逻辑连贯性：生成 → LLM 独立评估（每段功能/段间衔接/单主线）"""
import os
import re
import sys
import json
import subprocess

os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:0/mock")
os.environ.setdefault("OPENAI_API_KEY", "mock")
os.environ.setdefault("OPENAI_MODEL", "deepseek-v4-flash-free")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main

MODEL = os.getenv("OPENAI_MODEL", "deepseek-v4-flash-free")


def llm(prompt):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    f = "/tmp/momo_eval_in.json"
    with open(f, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False)
    r = subprocess.run(["minis-model-use", "run", "--model", MODEL, "--input", f],
                       capture_output=True, text=True, timeout=900)
    out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("proot info:"))
    parsed = json.loads(out)
    t = parsed.get("text", out)
    t = re.sub(r'^```(?:json)?\s*', '', t.strip())
    t = re.sub(r'\s*```$', '', t)
    return t


def fake_call_llm_json(prompt, temperature, max_tokens=16384, validator=None):
    last = None
    for attempt in range(1, 4):
        payload = {"model": MODEL, "messages": [
            {"role": "system", "content": "你是严谨的考研英语二命题专家。必须严格按要求输出纯JSON格式，不要输出任何Markdown标记或多余说明。"},
            {"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
        f = "/tmp/momo_llm_in.json"
        with open(f, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False)
        r = subprocess.run(["minis-model-use", "run", "--model", MODEL, "--input", f],
                           capture_output=True, text=True, timeout=900)
        out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("proot info:"))
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                content = parsed["text"]
                content = re.sub(r'^```(?:json)?\s*', '', content.strip())
                content = re.sub(r'\s*```$', '', content)
                result = json.loads(content)
            else:
                result = parsed
            if validator and (problem := validator(result)):
                last = f"validator: {problem}"
                continue
            return result
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"3次失败: {last}")


main.call_llm_json = fake_call_llm_json

TEST_WORDS = [
    "subsidy", "implement", "controversy", "advocate", "infrastructure",
    "incentive", "compliance", "deteriorate", "scrutiny", "allocate",
    "prevalent", "mitigate", "transparency", "undermine", "consensus",
]

EVAL_PROMPT = """你是考研英语二真题文章质量评审。下面是一篇AI生成的文章。请严格评估它是否像真题文章，重点检查逻辑连贯性：

1. 全文是否围绕单一中心议题（还是各段各说各话/像多篇拼凑）？
2. 段落功能是否递进（引入→背景/原因→证据/观点→争议/转折→收尾）？
3. 段间衔接是否自然（段首句是否承接上段）？列出每段首句。
4. 引用/数据/专家是否服务同一论点（还是孤立堆砌）？
5. 与真题的差距：有哪些"一眼假"的地方？

输出JSON：
{{"single_topic": "是/否+一句理由", "para_flow": "递进/松散/拼凑+一句理由",
  "first_sentences": ["段1首句", "段2首句", ...], "cohesion_score": 0-10,
  "topic_score": 0-10, "fake_flaws": ["缺点1", "缺点2"], "verdict": "总评一句话"}}

【文章】
{article}"""

if __name__ == "__main__":
    config = main.DIFFICULTY_CONFIG[2]
    art = main.gen_article_and_translation(TEST_WORDS[:12], 1, config)
    article = art["article"]
    wc = len(re.findall(r"[a-zA-Z']+", article))
    paras = article.split("\n\n")
    print(f"词数: {wc} | 段落: {len(paras)}\n", flush=True)
    print("=" * 60)
    print(article)
    print("=" * 60)
    ev = llm(EVAL_PROMPT.format(article=article))
    print("\n【LLM 评估】")
    print(ev)
    with open("test_output/coherence_check.json", "w", encoding="utf-8") as fp:
        json.dump({"article": article, "eval": ev}, fp, ensure_ascii=False, indent=1)

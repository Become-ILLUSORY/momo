#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地测试：monkeypatch main.call_llm_json 走 minis-model-use，实测生成质量。
用法：python3 test_local.py [难度1/2/3]
"""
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


def fake_call_llm_json(prompt, temperature, max_tokens=16384, validator=None):
    last = None
    for attempt in range(1, 4):
        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "你是严谨的考研英语二命题专家。必须严格按要求输出纯JSON格式，不要输出任何Markdown标记或多余说明。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        f = "/tmp/momo_llm_in.json"
        with open(f, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False)
        r = subprocess.run(["minis-model-use", "run", "--model", MODEL, "--input", f],
                           capture_output=True, text=True, timeout=900)
        out = "\n".join(l for l in r.stdout.splitlines() if not l.startswith("proot info:"))
        with open(f"/tmp/momo_llm_raw_{attempt}.txt", "w", encoding="utf-8") as fp:
            fp.write(out)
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
                print(f"⚠️ 第{attempt}次 validator: {problem}", flush=True)
                continue
            return result
        except Exception as e:
            last = str(e)
            print(f"⚠️ 第{attempt}次失败: {type(e).__name__}: {e}", flush=True)
    raise RuntimeError(f"3次尝试均失败: {last}")


main.call_llm_json = fake_call_llm_json

TEST_WORDS = [
    "subsidy", "implement", "controversy", "advocate", "infrastructure",
    "incentive", "compliance", "deteriorate", "scrutiny", "allocate",
    "prevalent", "mitigate", "transparency", "undermine", "consensus",
]

if __name__ == "__main__":
    level = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    config = main.DIFFICULTY_CONFIG[level]
    print(f"=== 难度{level} {config['name']} ===", flush=True)
    wl = TEST_WORDS[:12]
    extra = TEST_WORDS[12:]
    print("生成文章...", flush=True)
    art = main.gen_article_and_translation(wl, 1, config)
    wc = len(re.findall(r"[a-zA-Z']+", art["article"]))
    paras = art["article"].split("\n\n")
    print(f"文章词数: {wc}（目标{config['word_count']}）| 段落: {len(paras)}", flush=True)
    missing = main._missing_words(art["article"], wl)
    print(f"未入文单词: {missing or '无'}", flush=True)

    print("生成题目...", flush=True)
    qa = main.gen_questions_and_analysis(art["article"], wl, config, extra_words=extra)
    for i, q in enumerate(qa["questions"], 1):
        print(f"\nQ{i}. {q['question']}")
        for k in "ABCD":
            print(f"  {k}. {q['options'][k]}")
        print(f"  答案: {q['answer']}")

    out = {
        "config": config["name"],
        "article": art["article"],
        "translation": art["translation"],
        "word_count": wc,
        "paragraphs": len(paras),
        "questions": qa["questions"],
    }
    os.makedirs("test_output", exist_ok=True)
    with open("test_output/passage_tuned.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("\n已保存 test_output/passage_tuned.json", flush=True)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 LLM 批量分析英二真题 Part A：题材、首段手法、引用格式、结尾、题型、题干句式、正确项/干扰项手法。
每篇输出一个结构化标注对象，汇总统计后用于调教 momo 的生成 prompt。
"""
import json
import sys
import subprocess
import os

DB = "/var/minis/workspace/momo/data/english2_parta.json"
OUT = "/var/minis/workspace/momo/data/english2_analysis.json"
MODEL = "deepseek-v4-flash-free"

SYSTEM = """你是考研英语二命题研究专家，精通 2010-2026 年英语二阅读理解 Part A 真题的出题规律。
对给定的每篇真题，严格按 JSON 输出标注。只输出 JSON，不要任何其他文字。"""

USER_TMPL = """以下是 {year} 年考研英语二阅读理解 Part A 的四篇文章及题目（部分选项/文章可能含 OCR 噪音，不影响结构判断）。

请对每篇输出一个标注对象，包含：
- text_id: 篇号
- topic: 题材（如 艺术市场、家庭收入、公共政策…，用5-15字中文概括）
- domain: 领域分类（经济商业/社会文化/科技/教育心理/环境/公共政策/健康…）
- source_style: 文章可能的出处风格（如 报纸评论/杂志特稿/学术报道/观点专栏）
- opening: 首段引入手法（具体数据开场/事件案例开场/对比现象/设问/问题警示/背景陈述…，并附原文首句摘录前15词）
- citation: 文中引用格式列表（如 'says X, a Y at Z' / 'according to a survey by Z' / 'a study found that…' 等，每个附一例原文摘录）
- closing: 结尾方式（趋势预判/呼吁行动/专家建议/开放式问题/作者态度确认/…）
- qtypes: 5道题各题的题型，用以下类别：细节定位、推理判断、例证功能、人物观点、词义猜测、态度、主旨标题、写作目的、是非判断（三错一对/Which is true）。数组长度=题目数，如 ["细节定位","推理判断","例证功能","词义猜测","主旨标题"]
- stem_forms: 5道题题干句式模板（去掉具体内容后的骨架，如 "According to Paragraph N, ..." / "The author suggests that ..."），数组长度=题目数
- q_opening: 每题题干开头词（数组）
- correct_pattern: 正确选项的写法特征总结（如 上位概括/同义替换/数据转现象/具体案例泛化/反向表述…）
- distractor_techs: 本篇干扰项使用的手法列表（偷换概念/正反混淆/范围失当/因果倒置/部分真实/过度推断/无中生有/张冠李戴/以偏概全/绝对化…）

【题目数据】
{papers}

输出JSON：{{"year": {year}, "texts": [{{"text_id":1, ...}}, ...]}}"""


def call_llm(prompt: str) -> dict:
    """通过 minis-model-use 调用 LLM"""
    input_file = "/tmp/llm_analyze_in.json"
    with open(input_file, "w", encoding="utf-8") as f:
        json.dump({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]}, f, ensure_ascii=False)
    cmd = ["minis-model-use", "run", "--model", MODEL, "--input", input_file]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    out = r.stdout
    # 过滤 proot 噪音行
    lines = [l for l in out.splitlines() if not l.startswith("proot info:")]
    raw = "\n".join(lines).strip()
    try:
        parsed = json.loads(raw)
        # minis-model-use 可能返回 {model, text:"<json字符串>"} 包装
        if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
            t = parsed["text"].strip()
            t = re.sub(r'^```(?:json)?\s*', '', t)
            t = re.sub(r'\s*```$', '', t)
            return json.loads(t)
        return parsed
    except json.JSONDecodeError:
        # 尝试提取 JSON 块
        import re
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        print("LLM输出无法解析:", raw[:500], file=sys.stderr)
        raise


def fmt_papers(year: str) -> str:
    db = json.load(open(DB, encoding="utf-8"))
    ydata = db[year]
    parts = []
    for t in ydata["texts"]:
        parts.append(f"--- Text {t['text_id']} ---\n【文章】\n{t['article']}\n")
        for q in t["questions"]:
            opts = "\n".join(f"  {k}. {q['options'].get(k, '')}" for k in "ABCD")
            parts.append(f"【第{q['num']}题】{q['stem']}\n{opts}")
    return "\n\n".join(parts)


def main():
    years = sys.argv[1:] or [str(y) for y in range(2010, 2027)]
    result = {}
    done = {}
    if os.path.exists(OUT):
        done = json.load(open(OUT, encoding="utf-8"))
    result = dict(done)  # 保留已有结果，避免覆盖
    for y in years:
        if y in done:
            print(f"{y} 已有，跳过", flush=True)
            continue
        papers = fmt_papers(y)
        prompt = USER_TMPL.format(year=y, papers=papers)
        try:
            r = call_llm(prompt)
            result[y] = r
            print(f"{y} ✅ {len(r.get('texts', []))}篇", flush=True)
        except Exception as e:
            print(f"{y} ❌ {e}", flush=True)
            result[y] = {"error": str(e)}
        json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        time.sleep(1)
    print("done")


if __name__ == "__main__":
    import time
    main()

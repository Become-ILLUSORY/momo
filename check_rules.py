#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""规则化硬指标检查：把生成文章与真题分布逐项对标（不依赖 LLM 主观印象）。
用法：python3 check_rules.py <文章.txt或json>
"""
import re
import sys
import json
from collections import Counter

DB = "/var/minis/workspace/momo/data/english2_parta.json"

# 真题基准（来自 data/english2_parta.json 统计）
BENCH = {
    "words_median": 403, "words_p25": 387, "words_p75": 416,
    "paras_median": 6,
    "para_len": (65, 80),      # 每段词数参考区间
}

CONNECTOR_OPENERS = [
    "however", "but", "yet", "at the same time", "in response", "as a result",
    "while", "in practice", "ultimately", "in short", "nevertheless",
    "in recent years", "the past decade", "according", "experts", "critics",
    "some", "this", "such", "the", "one", "these", "that", "it", "they",
]
STRONG_CONNECTORS = ["however", "but", "yet", "at the same time", "in response",
                     "as a result", "while", "in practice", "ultimately", "nevertheless",
                     "in short"]

CITE_PATTERNS = [
    (r"says? [A-Z][a-z]+", "says 人名"),
    (r"according to (a |an |the )?(survey|study|report|research)", "according to 调查/研究"),
    (r"(study|survey|report) (of|by|found|shows?|showed|found)", "study/survey found"),
    (r"reports? in (her|his|the) (new )?book", "reports in her book 专著式"),
    (r"experts? reckon", "experts reckon"),
    (r"professor [A-Z]", "Professor 人名"),
    (r"([A-Z][a-z]+, (a|an) [a-z]+ (at|of) [A-Z])", "人名, 职位 at 机构"),
]


def load_article(path):
    txt = open(path, encoding="utf-8").read()
    if path.endswith(".json"):
        d = json.loads(txt)
        txt = d.get("article", d.get("text", txt))
    return txt


def check(article: str) -> dict:
    clean = re.sub(r"\*\*(.+?)\*\*", r"\1", article)  # 去掉加粗标记再统计
    paras = [p.strip() for p in clean.split("\n\n") if p.strip()]
    words = re.findall(r"[a-zA-Z']+", clean)
    wc = len(words)
    pc = len(paras)
    para_lens = [len(re.findall(r"[a-zA-Z']+", p)) for p in paras]

    # 段首衔接
    openers = []
    for p in paras:
        first = re.findall(r"[a-zA-Z']+", p)
        opener = " ".join(first[:3]).lower()
        openers.append(opener)
    strong = sum(1 for o in openers if any(o.startswith(c) or f" {c} " in f" {o} " for c in STRONG_CONNECTORS))

    # 引用命中
    cites = []
    for pat, name in CITE_PATTERNS:
        for m in re.finditer(pat, clean):
            cites.append(name)

    # 加粗词分布
    bold_paras = [len(re.findall(r"\*\*(.+?)\*\*", p)) for p in article.split("\n\n") if p.strip()]
    bold_total = sum(bold_paras)

    # 段长波动（变异系数）
    mean = sum(para_lens) / max(pc, 1)
    cv = (sum((x - mean) ** 2 for x in para_lens) / max(pc, 1)) ** 0.5 / max(mean, 1)

    verdict = []
    if not (BENCH["words_p25"] - 30 <= wc <= BENCH["words_p75"] + 45):
        verdict.append(f"词数 {wc} 偏离真题区间({BENCH['words_p25']}-{BENCH['words_p75']})")
    if not (4 <= pc <= 8):
        verdict.append(f"段落数 {pc} 偏离真题中位6段")
    if strong < max(1, pc // 2):
        verdict.append(f"段首强衔接词偏少({strong}/{pc}段)")
    if not (2 <= len(set(cites)) <= 4):
        verdict.append(f"引用处数 {len(set(cites))} 偏离真题2-4处")
    if bold_total == 0:
        verdict.append("无加粗目标词")

    return {
        "词数": wc, "段落": pc, "每段词数": para_lens, "段长CV": round(cv, 2),
        "段首句": openers, "强衔接段数": f"{strong}/{pc}",
        "引用命中": dict(Counter(cites)), "引用种类数": len(set(cites)),
        "加粗词分布(每段)": bold_paras, "加粗总数": bold_total,
        "问题": verdict or ["全部通过"],
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test_output/coherence_check.json"
    article = load_article(path)
    r = check(article)
    print(json.dumps(r, ensure_ascii=False, indent=1))

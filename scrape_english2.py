#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""爬取 csgraduates.com 考研英语二历年真题 Part A 阅读理解（2010-2026）。
输出 data/english2_parta.json：{year: [text1..text4]}，每篇含文章段落/题目/选项/答案/解析/损坏标记。
"""
import re
import json
import time
import requests

BASE = "https://www.csgraduates.com/study_methods/english/english2/{y}/"
OUT = "/var/minis/workspace/momo/data/english2_parta.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# 常见英语功能词/常用词表（用于损坏选项启发式检测）
COMMON = set("""the a an and or but if then than that this these those it its is are was were be been being
of to in for on with at by from as into through during after before above below between up down out off over under
again further then once here there when where why how all any both each few more most other some such no nor not
only own same so too very can will just should would could may might must about against among because between
have has had do does did doing make made makes take took taken give gave given get got gotten see saw seen know knew
known say said says tell told think thought find found found show showed shown mean meant become became become
leave left feel felt felt put put set set bring brought brought begin began begun keep kept held hold keep kept
let let run ran run move moved move lead led led understand understood understood stand stood stand lose lost lost
meet met met pay paid paid sit sat sat speak spoke spoken spend spent spent grow grew grown win won won
service government people company market work year time life way world man woman child children problem
new old good bad big small high low long short large great little early late recent important different
according study research report survey found says said experts analysts researchers officials consumers
one two three four five first second third last next final recent previous current another other
""".split())


def damaged_ratio(text: str) -> float:
    """估算选项文本损坏程度：非常见词的比例（越高越可能OCR损坏）"""
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 1.0
    bad = sum(1 for w in words if w not in COMMON and len(w) > 2)
    return bad / len(words)

def clean_text(html_frag: str) -> str:
    """清理HTML片段为纯文本，保留 \n\n 段落分隔"""
    frag = re.sub(r"<svg.*?</svg>", " ", html_frag, flags=re.S)
    frag = re.sub(r"<script.*?</script>", " ", frag, flags=re.S)
    frag = re.sub(r"<br\s*/?>", "\n", frag)
    frag = re.sub(r"</p>", "\n\n", frag)
    frag = re.sub(r"<[^>]+>", "", frag)
    frag = frag.replace("&rsquo;", "'").replace("&ldquo;", '"').replace("&rdquo;", '"')
    frag = frag.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&mdash;", "-").replace("&ndash;", "-")
    frag = frag.replace("&hellip;", "...").replace("&nbsp;", " ")
    return re.sub(r"\n{3,}", "\n\n", frag).strip()


def parse_year(year: int) -> dict:
    html = requests.get(BASE.format(y=year), headers=HEADERS, timeout=30).text
    # 定位 Part A 区域：第一个 Text h4 开始 → 第一个 Part B h4 结束（各年份 id 格式不一，需容错）
    text_re = re.compile(r'<h4[^>]*id=text-?(\d)[^>]*>', re.I)
    first_text = text_re.search(html)
    pb = re.search(r'<h4[^>]*id=part-b[^>]*>', html)
    if not first_text:
        return {"error": "找不到 Text h4 锚点"}
    start = first_text.start()
    end = pb.start() if pb and pb.start() > start else len(html)
    seg = html[start:end]

    texts = []
    text_starts = [(m.start(), m.group(1)) for m in text_re.finditer(seg)]
    for si, (start, num) in enumerate(text_starts):
        tend = text_starts[si + 1][0] if si + 1 < len(text_starts) else len(seg)
        tseg = seg[start:tend]

        # 文章段落：h4 之后到第一个 h5 题号
        first_q = tseg.find("<h5 ")
        article_html = tseg[tseg.find(">") + 1:first_q if first_q != -1 else len(tseg)]
        paras = [p for p in clean_text(article_html).split("\n\n") if p.strip()]
        # 合并单词太少且以标点结尾的段落（OCR把连续句断行）
        merged = []
        for p in paras:
            if merged and len(p.split()) < 40 and not p.endswith((".", "?", '"', "!")):
                merged[-1] += " " + p
            else:
                merged.append(p)
        article = "\n\n".join(merged)

        # 题目
        questions = []
        for qm in re.finditer(r'<h5 id=(\d+)>(?:</h5>)?\s*(\d+)\s*</h5>(.*?)(?=<h5 id=|\Z)', tseg, re.S):
            qnum = qm.group(1)
            qbody = qm.group(3)
            # 题干：第一个 p
            stem_m = re.search(r"<p[^>]*>(.*?)</p>", qbody, re.S)
            stem = clean_text(stem_m.group(1)) if stem_m else ""
            # 选项容器
            opt_m = re.search(r'<div class="choice-container[^"]*"[^>]*data-answer=([A-D])[^>]*>(.*?)<div class=feedback-area', qbody, re.S)
            answer = ""
            options = {}
            damaged = []
            if opt_m:
                answer = opt_m.group(1)
                obody = opt_m.group(2)
                for om in re.finditer(r'<span class=choice-label>([A-D])\.</span>\s*<span class=choice-text>(.*?)</span>', obody, re.S):
                    letter, txt = om.group(1), clean_text(om.group(2))
                    options[letter] = txt
                    if damaged_ratio(txt) > 0.4:
                        damaged.append(letter)
            # 解析
            exp_m = re.search(r'<div class=explanation[^>]*>(.*?)</div>\s*</div>', qbody, re.S)
            analysis = clean_text(exp_m.group(1)) if exp_m else ""
            # 从解析中提取正确答案（兜底）
            if not answer:
                ca = re.search(r'correct-answer-text>([A-D])', qbody)
                if ca:
                    answer = ca.group(1)
            if stem or options:
                questions.append({
                    "num": int(qnum), "stem": stem, "options": options,
                    "answer": answer, "analysis": analysis,
                    "damaged_opts": damaged,
                })

        texts.append({
            "text_id": int(num), "article": article,
            "para_count": len(merged), "questions": questions,
        })
    return {"year": year, "texts": texts}


def main():
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    db = {}
    years = list(range(2010, 2027))
    for i, y in enumerate(years, 1):
        try:
            r = parse_year(y)
            db[str(y)] = r
            nq = sum(len(t["questions"]) for t in r.get("texts", []))
            print(f"[{i}/{len(years)}] {y}: {len(r.get('texts',[]))}篇 {nq}题 {'ERROR' if r.get('error') else ''}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(years)}] {y}: FAIL {e}", flush=True)
            db[str(y)] = {"error": str(e)}
        time.sleep(1.5)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=1)
    print("saved:", OUT)


if __name__ == "__main__":
    main()

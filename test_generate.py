"""单篇生成测试：验证出题质量是否达预期，并模拟4篇组卷检查PDF排版。

用法：
    python test_generate.py [难度1/2/3，默认2]

需要配置 LLM 接口（环境变量，或写在项目根目录 .env 文件中，已被gitignore）：
    OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL

输出到 test_output/：
    passage.json     生成的文章+题目原始数据
    single.pdf       单篇试卷（若本机装有weasyprint）
    full_paper.pdf   同一篇复制4份模拟组满整卷，检查完整排版
"""
import os
import re
import sys
import json

# 必须在 import main 之前准备好环境变量（main.py 在导入时读取配置）
_env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_file):
    with open(_env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

_missing_env = [k for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
                if not os.getenv(k)]
if _missing_env:
    print(f"❌ 缺少配置: {', '.join(_missing_env)}（设置环境变量或写入项目根目录 .env 文件）")
    sys.exit(1)

try:
    import weasyprint  # noqa: F401
    HAS_WEASYPRINT = True
except Exception:
    # 本机缺weasyprint/pango时仍可跑文本质量检查，只跳过PDF
    import types
    wp = types.ModuleType("weasyprint")
    wp.HTML = object
    sys.modules["weasyprint"] = wp
    HAS_WEASYPRINT = False

import main

# 模拟一组当日单词（约15词，混合考研高频词）
TEST_WORDS = [
    "subsidy", "implement", "controversy", "advocate", "infrastructure",
    "incentive", "compliance", "deteriorate", "scrutiny", "allocate",
    "prevalent", "mitigate", "transparency", "undermine", "consensus",
]

STEM_PATTERNS = [
    r"According to",
    r"It can be (inferred|learned)",
    r"It is implied",
    r"The author",
    r"illustrates|mentioned to show|cited to",
    r"(best|suitable) title",
    r"as a result of|One reason",
    r"attitude toward",
    r"What (is|does|do|did|would)",
    r"Which of the following",
    r"Compared with",
    r"would agree that",
]

passed, warned, failed = [], [], []


def check(name, ok, detail="", warn_only=False):
    if ok:
        passed.append(name)
        print(f"  ✅ {name}")
    elif warn_only:
        warned.append(name)
        print(f"  ⚠️ {name}{'：' + detail if detail else ''}")
    else:
        failed.append(name)
        print(f"  ❌ {name}{'：' + detail if detail else ''}")


def run_checks(result, config):
    article = result["article"]
    translation = result["translation"]
    questions = result["questions"]
    plain = article.replace("**", "")
    paras = [p for p in article.split("\n\n") if p.strip()]

    print("\n── 文章质量 ──")
    wc = len(plain.split())
    lo, hi = (int(x) for x in config["word_count"].split("-"))
    check(f"词数 {wc}（要求{config['word_count']}）",
          lo * 0.85 <= wc <= hi * 1.15, warn_only=True)
    check(f"段落数 {len(paras)}（要求5-7）", 5 <= len(paras) <= 7, warn_only=True)
    check("含**加粗**标记", "**" in article)
    missing = main._missing_words(article, TEST_WORDS)
    check(f"目标单词覆盖 {len(TEST_WORDS) - len(missing)}/{len(TEST_WORDS)}",
          not missing, f"缺 {', '.join(missing)}", warn_only=True)
    check("翻译段落数与原文一致",
          len([p for p in translation.split("\n\n") if p.strip()]) == len(paras),
          warn_only=True)

    print("\n── 题目质量 ──")
    check(f"题目数量 {len(questions)}/5", len(questions) == 5)

    stem_hits = sum(
        1 for q in questions
        if any(re.search(p, q.get("question", "")) for p in STEM_PATTERNS)
    )
    check(f"真题句式题干 {stem_hits}/5", stem_hits >= 3,
          "题干句式偏离真题风格", warn_only=True)

    answers = [q.get("answer", "") for q in questions]
    check(f"答案分布 {'/'.join(answers)}（≥3种字母）", len(set(answers)) >= 3, warn_only=True)
    consec = any(answers[i] == answers[i + 1] == answers[i + 2]
                 for i in range(len(answers) - 2))
    check("无3题连续相同答案", not consec, warn_only=True)

    for i, q in enumerate(questions, 1):
        opts = q.get("options", {})
        lens = [len(str(opts.get(k, "")).split()) for k in "ABCD"]
        check(f"第{i}题选项长度均衡 {lens}", max(lens) - min(lens) <= 6, warn_only=True)
        ana = q.get("analysis", "")
        tags = [t for t in ("定位原文", "选项分析", "陷阱类型") if f"【{t}】" in ana]
        check(f"第{i}题解析含三要素（{len(tags)}/3）", len(tags) == 3,
              f"缺{set(('定位原文', '选项分析', '陷阱类型')) - set(tags)}", warn_only=True)

    word_in_q = sum(
        1 for w in TEST_WORDS
        if any(w.lower() in json.dumps(
            [q.get("question", ""), q.get("options", {})], ensure_ascii=False).lower()
            for q in questions)
    )
    check(f"题干/选项复现目标单词 {word_in_q} 个", word_in_q >= 1, warn_only=True)


def main_test():
    difficulty = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    config = main.DIFFICULTY_CONFIG[difficulty]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output")
    os.makedirs(out_dir, exist_ok=True)

    print(f"🧪 模型：{main.OPENAI_MODEL} @ {main.OPENAI_BASE_URL}")
    print(f"🧪 难度：{config['name']}｜单词数：{len(TEST_WORDS)}")

    result = main.generate_passage(out_dir, TEST_WORDS, 1, config, "[test]")
    with open(os.path.join(out_dir, "passage.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    run_checks(result, config)

    print("\n── 组卷排版 ──")
    if HAS_WEASYPRINT:
        pdf = main.html_to_pdf(main.build_pdf_html([result], TEST_WORDS, config))
        with open(os.path.join(out_dir, "single.pdf"), "wb") as f:
            f.write(pdf)
        print(f"  ✅ 单篇PDF {len(pdf)//1024}KB → test_output/single.pdf")
        # 同一篇复制4份，模拟组满整卷的排版（分页、答案区、翻译区）
        pdf4 = main.html_to_pdf(main.build_pdf_html([result] * 4, TEST_WORDS * 4, config))
        with open(os.path.join(out_dir, "full_paper.pdf"), "wb") as f:
            f.write(pdf4)
        print(f"  ✅ 4篇整卷PDF {len(pdf4)//1024}KB → test_output/full_paper.pdf")
    else:
        print("  ⚠️ 本机未安装weasyprint，跳过PDF（pip install weasyprint）")

    print(f"\n{'═' * 50}")
    print(f"通过 {len(passed)}｜警告 {len(warned)}｜失败 {len(failed)}")
    if failed:
        print(f"❌ 硬性失败：{', '.join(failed)}")
        sys.exit(1)
    print("🎉 达到预期" + ("（含警告，建议人工复核 passage.json / PDF）" if warned else ""))


if __name__ == "__main__":
    main_test()

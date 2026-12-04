import os
import re
import sys
import json
import time
import shutil
import tempfile
import threading
import requests
import smtplib
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from email.header import Header
from email.utils import formataddr
from weasyprint import HTML
import html as _html_mod

try:
    from rag.retriever import Retriever
    from rag.citations import (
        build_prompt_context,
        build_retrieval_metadata,
        format_references,
    )
    _RAG_AVAILABLE = True
    _RAG_IMPORT_ERROR = None
except Exception as _rag_exc:  # 允许在没装 RAG 依赖时退化为原流程
    _RAG_AVAILABLE = False
    _RAG_IMPORT_ERROR = _rag_exc

# ===================== 配置读取 =====================
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))
WORDS_PER_TEXT = int(os.getenv("WORDS_PER_TEXT", "25"))
MAX_TEXTS = int(os.getenv("MAX_TEXTS", "4"))
PASSAGE_WORKERS = int(os.getenv("PASSAGE_WORKERS", "3"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))
API_MAX_RETRIES = int(os.getenv("API_MAX_RETRIES", "3"))
RAG_ENABLED = os.getenv("RAG_ENABLED", "1") == "1"
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_MAX_CHARS = int(os.getenv("RAG_MAX_CHARS", "800"))
RAG_MIN_COPY_NGRAM = int(os.getenv("RAG_MIN_COPY_NGRAM", "10"))

BEIJING_TZ = timezone(timedelta(hours=8))
TODAY = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")

_retriever = None
_retriever_lock = threading.Lock()


def get_retriever():
    """Lazy singleton; BM25 index build is cheap but shared across threads."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = Retriever()
    return _retriever


def mask_email(email: str) -> str:
    """将邮箱地址脱敏，如 u***@example.com"""
    if not email or "@" not in email:
        return "***"
    user, domain = email.split("@", 1)
    if len(user) <= 1:
        masked_user = "*"
    else:
        masked_user = user[0] + "***"
    return f"{masked_user}@{domain}"

DIFFICULTY_CONFIG = {
    1: {"name": "基础档", "word_count": "350-390",
        "sentence_rule": "长难句占比低于15%，从句嵌套不超过1层",
        "vocab_rule": "使用考研大纲基础释义，无生僻义",
        "question_rule": "3道细节题+1道推理题+1道主旨/态度题，干扰项简单，侧重词义识别",
        "temperature": 0.5},
    2: {"name": "标准档（英二真题难度）", "word_count": "400-440",
        "sentence_rule": "长难句占比15%-20%，从句嵌套不超过2层",
        "vocab_rule": "全文以考研大纲词汇的核心常用释义为主（约85%，对标真题），仅目标单词以外的词汇可少量使用真题高频熟词僻义（不超过10%）",
        "question_rule": "按英二真题位置规律：第1题细节定位；第2-4题细节/推理为主，可穿插1道词义猜测题或例证题或人物观点题；第5题主旨/态度/推理收尾。干扰项覆盖偷换概念、过度推断、无中生有、以偏概全、正反混淆、范围失当、因果倒置、绝对化、张冠李戴",
        "temperature": 0.6},
    3: {"name": "强化档（英二上限难度）", "word_count": "420-460",
        "sentence_rule": "长难句占比20%-25%，含嵌套从句、插入语等复杂结构",
        "vocab_rule": "仅目标单词以外的词汇可适度使用熟词僻义与一词多义（10%-15%，对标真题上限），且上下文必须提供推断词义的线索",
        "question_rule": "按英二真题位置规律：第1题细节定位；第2-4题细节/推理为主，必含1道词义猜测题或例证题；第5题主旨/态度/推理收尾，正确选项对原文的改写更抽象（概括浓缩、例证抽象化为主）。干扰项迷惑性更强，偷换概念、过度推断、无中生有、以偏概全、绝对化为主",
        "temperature": 0.65},
}


def load_users() -> list[dict]:
    """从 USERS 环境变量加载用户列表，回退到单用户模式"""
    users_json = os.getenv("USERS", "")
    if users_json:
        return json.loads(users_json)
    # 兼容单用户模式
    token = os.getenv("MAIMEMO_TOKEN", "")
    email = os.getenv("EMAIL_TO", "")
    difficulty = int(os.getenv("DIFFICULTY_LEVEL", "2"))
    if token and email:
        return [{"maimemo_token": token, "email": email, "difficulty": difficulty}]
    return []


# ===================== 通用重试 =====================
class _Retryable(Exception):
    """标记为可重试的临时性错误（限流、服务端错误、输出不合格等）"""


# ===================== 墨墨 API =====================
def _maimemo_post(path: str, token: str, body: dict | None = None) -> dict:
    url = f"https://open.maimemo.com/open/api/v1/{path}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    last_err = ""
    for attempt in range(1, API_MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=15)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise _Retryable(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.json()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                json.JSONDecodeError, _Retryable) as e:
            last_err = str(e) or type(e).__name__
            if attempt < API_MAX_RETRIES:
                time.sleep(attempt * 3)
    raise RuntimeError(f"墨墨API请求失败（已重试{API_MAX_RETRIES}次）{path}: {last_err}")


def get_today_progress(token: str) -> dict:
    """获取今日学习进度：{finished, total, study_time}"""
    data = _maimemo_post("study/get_study_progress", token)
    return data.get("data", {}).get("progress", {})


def get_today_items(token: str, limit: int = 1000) -> list[dict]:
    """获取今日学习单词，含first_response（当天反馈）和is_new字段"""
    data = _maimemo_post("study/get_today_items", token, {"limit": min(limit, 1000)})
    items = data.get("data", {}).get("today_items", [])
    return [it for it in items if it.get("voc_spelling")]


def query_study_records(token: str, spellings: list[str]) -> dict[str, dict]:
    """批量查询学习记录，返回 {拼写小写: 记录}，含tags(STICKING顽固/WELL_FAMILIAR熟知)和study_count"""
    data = _maimemo_post("study/query_study_records", token,
                         {"spellings": spellings[:1000], "limit": 1000})
    records = data.get("data", {}).get("records", [])
    return {r["voc_spelling"].lower(): r for r in records if r.get("voc_spelling")}


# 反馈的记忆强度基准分（越低越薄弱，排序越靠前）
_RESPONSE_SCORE = {
    "FORGET": 0,                 # 忘记：最优先强化
    "CANCEL_WELL_FAMILIAR": 10,  # 取消熟知：说明之前高估了
    "VAGUE": 15,                 # 模糊
    None: 40,                    # 无有效反馈：中间优先级
    "FAMILIAR": 60,              # 认识
    "WELL_FAMILIAR": 90,         # 熟知：基本不需要强化
}


def _has_tag(rec: dict, tag: str) -> bool:
    """tags实测返回列表（如['STICKING']），文档写的是字符串，两者都兼容"""
    tags = rec.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    return tag in tags


def _effective_response(item: dict, rec: dict) -> str | None:
    """当天反馈优先；还没背到的词（UNSPECIFIED）回退用学习记录里的上次反馈"""
    for resp in (item.get("first_response"), rec.get("last_response")):
        if resp in _RESPONSE_SCORE:
            return resp
    return None


def sort_words_by_weakness(items: list[dict], records: dict[str, dict]) -> list[str]:
    """按记忆薄弱程度排序：忘记 > 顽固词 > 模糊 > 新词 > 认识 > 熟知"""
    def score(it):
        rec = records.get(it["voc_spelling"].lower(), {})
        s = _RESPONSE_SCORE[_effective_response(it, rec)]
        if _has_tag(rec, "STICKING"):     # 墨墨标记的顽固单词
            s -= 25
        elif _has_tag(rec, "WELL_FAMILIAR"):
            s += 30
        if it.get("is_new"):              # 新学单词需要语境巩固
            s -= 10
        if rec.get("study_count", 0) >= 8 and not _has_tag(rec, "WELL_FAMILIAR"):
            s -= 10                       # 背了很多遍仍未熟知，属于老大难
        return s
    return [it["voc_spelling"] for it in sorted(items, key=score)]


def split_into_groups(words: list, words_per_group: int = WORDS_PER_TEXT,
                      max_groups: int = MAX_TEXTS) -> list[list[str]]:
    """将按薄弱度排序的单词分组，篇数不超过max_groups。

    全局最薄弱的 n×words_per_group 个词构成"嵌入池"（进文章，强化最深），
    其余构成"复现池"（进题干/选项）。两池分别交错分到各组，
    每组 = 嵌入词（前段，≤words_per_group个）+ 复现词（后段），各篇难词分布均匀。
    """
    if not words:
        return []
    n = min(max_groups, (len(words) + words_per_group - 1) // words_per_group)
    embed_pool = words[:n * words_per_group]
    extra_pool = words[n * words_per_group:]
    return [embed_pool[i::n] + extra_pool[i::n] for i in range(n)]


# ===================== LLM 调用 (JSON模式) =====================
def _extract_json(content: str) -> dict:
    """从模型输出中提取JSON对象，容忍```json围栏和前后杂质"""
    content = content.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.S)
    if m:
        content = m.group(1)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end > start:
            return json.loads(content[start:end + 1])
        raise


def call_llm_json(prompt: str, temperature: float, max_tokens: int | None = None,
                  validator=None) -> dict:
    # 输出上限环境变量化：关思考时16384足够；保留思考(LLM_DISABLE_THINKING=0)时建议调大（如65536）
    if max_tokens is None:
        max_tokens = int(os.getenv("LLM_MAX_TOKENS", "16384"))
    """调用LLM并解析JSON输出。

    可重试：限流(429)、服务端错误(5xx)、网络异常、超时、输出截断、
    JSON解析失败、validator结构校验不通过。
    不重试：4xx客户端错误（key无效、模型名错误等），立即抛出。
    """
    url = f"{OPENAI_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    # 推理型模型（如 deepseek 系列）默认开思考会吃满 max_tokens 导致正文截断，
    # 默认关闭思考（OpenCode 中转实测支持；其他中转未知字段通常被忽略）
    disable_thinking = os.getenv("LLM_DISABLE_THINKING", "1") == "1"
    feedback = []  # 上次输出不合格的原因，重试时反馈给模型
    cur_max_tokens = max_tokens  # 正文截断时翻倍配额重试

    last_err = "未知错误"
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        wait = min(60, 3 * 2 ** attempt)  # 6s → 12s → 24s → 48s → 60s
        messages = [
            {"role": "system", "content": "你是严谨的考研英语二命题专家。必须严格按要求输出纯JSON格式，不要输出任何Markdown标记或多余说明。"},
            {"role": "user", "content": prompt},
        ]
        # 重试时把校验失败原因反馈给模型，让它针对修正（盲重试对超长/结构错误无效）
        for fb in feedback:
            messages.append({"role": "user",
                             "content": f"【上次输出不合格】{fb}。请针对该问题修正后，重新输出完整的JSON，不要省略任何字段。"})
        payload = {
            "model": OPENAI_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": cur_max_tokens,
            "response_format": {"type": "json_object"},
        }
        if disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = min(120, max(wait, int(retry_after)))
                raise _Retryable(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if resp.status_code >= 400:
                raise RuntimeError(f"LLM请求被拒绝（不重试）HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                r = data.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                if r == 0 and cur_max_tokens < 131072:
                    cur_max_tokens *= 2
                    raise _Retryable(f"输出被截断（正文超长，配额翻倍至{cur_max_tokens}重试）")
                raise _Retryable(f"输出被截断（reasoning:{r}）")

            content = (choice.get("message") or {}).get("content") or ""
            if not content.strip():
                raise _Retryable("模型返回空内容")

            result = _extract_json(content)
            if validator and (problem := validator(result)):
                feedback.append(problem)
                raise _Retryable(f"输出结构校验失败: {problem}")
            return result

        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_err = f"网络异常: {type(e).__name__}"
        except json.JSONDecodeError as e:
            last_err = f"JSON解析失败: {e}"
        except (KeyError, IndexError, TypeError) as e:
            last_err = f"响应格式异常: {type(e).__name__}: {e}"
        except _Retryable as e:
            last_err = str(e)

        if attempt < LLM_MAX_RETRIES:
            print(f"⚠️ {last_err}，{wait}s后重试（{attempt}/{LLM_MAX_RETRIES}）")
            time.sleep(wait)

    raise RuntimeError(f"LLM调用失败（已重试{LLM_MAX_RETRIES}次）: {last_err}")


# ===================== 文件缓存 =====================
def save_json(work_dir, idx, name, data):
    with open(os.path.join(work_dir, f"p{idx}_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(work_dir, idx, name):
    path = os.path.join(work_dir, f"p{idx}_{name}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ===================== 核心生成步骤 (2步走) =====================
_CJK_RE = re.compile(r'[一-鿿]')


def _cjk_ratio(text: str) -> float:
    return len(_CJK_RE.findall(text)) / max(len(text), 1)


def _word_ngrams(text: str, n: int) -> set[str]:
    words = re.findall(r"[a-z']+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def _validate_no_copy(article: str, references: list, n: int) -> str | None:
    """Reject verbatim n-gram overlap with retrieved passages; style borrowing is fine."""
    if not references or n <= 0:
        return None
    reference_text = "\n".join(result.passage.article for result in references)
    overlap = _word_ngrams(article, n) & _word_ngrams(reference_text, n)
    if overlap:
        sample = sorted(overlap)[0]
        return f"文章与参考真题出现连续{n}词重合（{sample}），请改写，不得复制原句"
    return None


def _validate_art_trans(d: dict, max_words: int = 0, min_bold: int = 0) -> str | None:
    """校验文章+翻译的结构与语言，返回问题描述；None表示通过"""
    article = d.get("article")
    if not isinstance(article, str) or len(article.split()) < 100:
        return "article缺失或过短"
    if _cjk_ratio(article) > 0.02:
        return "article混入了中文内容（应为纯英文文章）"
    if max_words and len(re.findall(r"[a-zA-Z']+", article)) > max_words:
        return f"article过长（{len(article.split())}词，上限{max_words}）"
    if min_bold:
        bolded = re.findall(r"\*\*(.+?)\*\*", article)
        if len(bolded) < min_bold:
            return (f"加粗标记不足：仅{len(bolded)}个目标单词被**包裹（要求至少{min_bold}个）。"
                    "目标单词必须用两个星号**包裹，如 **subsidy**，这是格式硬性要求")
    translation = d.get("translation")
    if not isinstance(translation, str) or not translation.strip():
        return "translation缺失"
    if _cjk_ratio(translation) < 0.2:
        return "translation不是中文（疑似字段内容错位）"
    return None


def _validate_qa(d: dict) -> str | None:
    """校验题目结构，顺带规范化answer字段"""
    qs = d.get("questions")
    if not isinstance(qs, list) or len(qs) < 5:
        n = len(qs) if isinstance(qs, list) else 0
        return f"questions数量不足（{n}/5）"
    for i, q in enumerate(qs, 1):
        if not isinstance(q, dict) or not q.get("question"):
            return f"第{i}题缺少题干"
        opts = q.get("options")
        if not isinstance(opts, dict) or any(not opts.get(k) for k in "ABCD"):
            return f"第{i}题选项不完整"
        if _CJK_RE.search(str(q["question"]) + "".join(str(opts.get(k, "")) for k in "ABCD")):
            return f"第{i}题题干或选项混入了中文（应为纯英文）"
        ans = str(q.get("answer", "")).strip().upper()
        if not ans or ans[0] not in "ABCD":
            return f"第{i}题答案无效: {q.get('answer')!r}"
        q["answer"] = ans[0]
        analysis = q.get("analysis")
        if not analysis:
            return f"第{i}题缺少解析"
        if not _CJK_RE.search(str(analysis)):
            return f"第{i}题解析不是中文"
    return None


def gen_article_and_translation(word_list, text_idx, config, retrieved=None):
    if retrieved is None and RAG_ENABLED and _RAG_AVAILABLE:
        try:
            retrieved = get_retriever().search(" ".join(word_list), top_k=RAG_TOP_K)
        except Exception as exc:
            print(f"⚠️ RAG 检索失败，回退无检索生成: {exc}", flush=True)
            retrieved = []
    retrieved = retrieved or []
    if len(word_list) > 18:
        wc_rule = (f"{config['word_count']}词；本篇目标单词较多（{len(word_list)}个），"
                   "词数可放宽至最多500词、段数6-8段，优先保证每个单词的语境自然典型")
    else:
        wc_rule = (f"{config['word_count']}词（硬性要求：写完后逐段清点，超出上限必须删减冗余修饰语，"
                   "宁可句子紧凑也不要超词；词数不达标视为不合格）")
    rag_section = ""
    if retrieved:
        rag_section = (
            "\n【参考真题片段（检索增强，仅用于风格与结构参考）】\n"
            f"以下 {len(retrieved)} 篇是从 2010-2026 英二 Part A 中检索出的相似真题。"
            "只借鉴题材、段落节奏、论证结构和语言难度，禁止复制原句，禁止复述其中的具体事件、人名、数据；"
            f"生成文章与参考片段不得出现连续 {RAG_MIN_COPY_NGRAM} 个单词相同。\n\n"
            f"{build_prompt_context(retrieved, RAG_MAX_CHARS)}\n"
        )
    prompt = f"""请根据提供的单词列表，撰写一篇考研英语二阅读理解Part A风格的文章及其中文翻译。

【文章风格要求（对标英二历年真题Text，2010-2026统计校准）】
1. 体裁与主题：英美外刊评论/特稿风格（The Guardian、The Atlantic等社会版），背景设定在英国或美国社会。真题题材分布（按出现频率）：社会文化与生活方式（29%）> 公共政策与治理（24%）> 商业经济与就业（18%）≈ 教育心理（18%）> 环境（7%）> 科技（4%）。选题要贴近英美普通人日常关注的社会议题（如住房、就业、育儿、消费、税收、医疗、教育），避免过于专业的学术话题。主题任选其一：社会现象与生活方式、公共政策与治理、商业经济与就业、科技对社会的影响、环境与城市、教育与心理。
2. 词数：{wc_rule}（硬性要求，写完后自行清点，不足则扩写）。真题每篇约400-440词、5-6段，每段约65-80词，不要输出文章标题（真题Text无标题）。
3. 首段引入方式（真题以背景陈述与事件案例开场为主流，约占四成，其余手法轮换使用）：
   - 背景陈述开场（最常用，如"The past decade has seen ..."式，客观铺陈社会现象）
   - 具体事件或案例开场（如某人/某公司/某城市的具体事例）
   - 对话式/直击读者开场（真题真实存在，如"Ask people about public libraries and a certain image springs to mind ..."式，用第二人称或大众视角引入）
   - 具体数据开场（"Eight million ... each year"式）
   - 现象对比（大众印象 vs 实际情况）
   - 问题警示开场
   - 设问开场（少用）
4. 主体展开：背景与原因分析 → 研究结论或专家观点 → 典型案例或反方观点。全文引用2-4处虚构但合理的研究、机构、专家，使用真题固定引用格式：
   - "says [人名], a [职位] at [机构]" / "said [人名], chief executive of [机构]"
   - "according to a survey by [机构]" / "a 2024 study of [样本] found that ..."
   - 学者专著式（真题高频，如"Sociologist Catherine Kohler Riessman reports in her new book Divorce Talk that ..."）："[职称] [人名] reports in her/his new book [书名] that ..."
   - "experts reckon that ..."（真题常用）
   引用要专家观点与数据/民调混合，不要全是同一种；引用力度可轻可重（真题有的文章只提官方统计/年度调查，不一定要每篇都出现人名）。
5. 语气要求（真题外刊评论的核心特征，务必模仿）：客观但**有温度、有态度**——允许使用柔性评价词（of course / too many / surely / sadly / even / hardly）含蓄表达作者立场，用具体细节的并置让读者自己得出判断，而非直接说教。数据要具体到可感知的量级（真题"230 libraries closed"式），少用抽象百分比口号。结尾方式（真题以作者态度确认为主，占两成以上，其次为呼吁行动、专家建议、趋势预判、开放式问题）：作者态度确认／呼吁行动（可对读者直接建议）／专家建议／趋势预判／开放式问题，行文客观但隐含作者态度与倾向，为推理题和态度题留出命题空间。
{rag_section}
【逻辑主线要求（最高优先级，与目标单词并列）】
1. 全文必须围绕**一个具体的中心议题**展开：不是泛泛的社会话题，而是某一项具体政策、事件、研究或争议（真题如"英国小镇对空置商铺征占用税引发争议"、"美国最高法院关于基因专利的裁决"、"欧洲职场女性配额政策之争"）。第1段就要点明该具体议题，全篇只推进这一个议题的讨论，禁止中途换话题、禁止并列堆砌多个话题。
2. 段落功能地图（按此规划段落，5-6段时用标准分配；段落数多可拆细、少可合并）：
   - 第1段：用现象/事件/数据引出具体议题，末尾点明矛盾或问题所在（为后文留钩子）
   - 第2段：政策/趋势的缘起与背景，或原因分析（承接第1段的问题）
   - 第3段：正方立场/专家观点/研究证据（含引用），直接回应第2段
   - 第4段：反方立场/现实阻力/争议（转折），或补充另一侧面
   - 末段：作者态度确认/建议/趋势收尾，明确呼应首段议题并给出判断
3. 段落间必须用逻辑衔接（真题手法：however/but/yet/at the same time/in response/as a result/while/in practice/ultimately等），且**每段首句必须承接上段末句讨论的对象**（提到上段的关键对象再推进），禁止每段另起炉灶、各说各话。写完自查：把每段首句连读，应是一条环环相扣的论证线索；若某段首句可以独立成一篇新文章的开头，则说明衔接失败，必须重写。
4. 段落长短必须参差（真题段落约50-100词、长短交错，不要每段一样长）：全篇至少有一段明显较长（90-110词，用于展开证据/案例），至少有一段明显较短（50-65词，用于转折或收束），其余段落在其间浮动。段内要有具体细节展开（具体数字、具体案例、具体场景），避免空泛议论。
5. 同一案例、同一数据来源、同一专家在不同段落被再次提及时，表述保持一致；引用分散在全篇（共2-3处），不要每段都堆一个"某年某机构调查"。
6. 语言难度：{config['sentence_rule']}；{config['vocab_rule']}。
7. 目标单词使用规则（最高优先级，本文的核心目的是强化记忆这些单词）：
   - 必须自然融入所有给定的目标单词，每个单词用 **加粗** 标记，允许必要的语法变形（时态、单复数、词性派生）。
   - 每个目标单词必须使用其考研大纲的核心常用释义（即背单词书上的首要义项），置于语义线索清晰的具体语境中，读者根据上下文能印证词义。
   - 严禁将目标单词用于生僻义、抽象引申义或隐喻用法；宁可句子朴素一些，也要保证词义典型、准确。
   - **分散嵌入**：目标单词均匀分布到全篇各段（每段约2-4个），同一段落内禁止连续两个句子都含加粗词；**每句至多1个加粗词**，加粗词之间至少隔开一句普通句子。写完后通读：若某一段加粗词密度明显高于其他段，或感觉"词汇堆砌"，则调整语序、拆分或改写句子，让文章读起来像正常外刊文章，而不是单词展览。

【目标单词】
{', '.join(word_list)}

【输出JSON格式】
{{
  "article": "纯英文文章正文（不得混入任何中文，中文翻译只放在translation字段），段落间用\\n\\n分隔，目标单词用**包裹",
  "translation": "中文翻译，逐段对应，段落间用\\n\\n分隔"
}}"""
    # 词数上限 = 范围上限 + 60（容忍小幅超出；真机模型若不守词数会触发重试）
    import re as _re
    _m = _re.search(r"(\d+)-(\d+)", config["word_count"])
    _max_wc = int(_m.group(2)) + 60 if _m else 0
    _min_bold = max(6, int(len(word_list) * 0.6))

    def _validator(d):
        problem = _validate_art_trans(d, max_words=_max_wc, min_bold=_min_bold)
        if problem:
            return problem
        return _validate_no_copy(d.get("article", ""), retrieved, RAG_MIN_COPY_NGRAM)

    result = call_llm_json(prompt, config["temperature"], validator=_validator)
    result["references"] = format_references(retrieved)
    result["retrieval"] = build_retrieval_metadata(retrieved)
    result["rag_query"] = " ".join(word_list)
    return result


def gen_questions_and_analysis(article, word_list, config, extra_words=()):
    extra_section = ""
    if extra_words:
        extra_section = f"""

【必须优先复现的单词】（以下{len(extra_words)}个单词未进入文章，命题时把它们作为题干和选项的优先用词：目标是全部复现，至少复现三分之二，同样使用核心常用释义。干扰项、正确答案的同义替换、题干的设问都尽量从这些词中取材；确实无法自然融入的才可放弃，不得为凑单词写出不通顺的选项）
{', '.join(extra_words)}"""
    prompt = f"""基于以下文章，命制5道考研英语二阅读理解Part A风格的四选一选择题，并附答案和解析。只出阅读理解选择题，不出其他题型。

【文章内容】
{article}

【题型与顺序（对标2010-2026英二真题统计规律）】
1. 题型分配：{config['question_rule']}。
2. 位置规律（真题统计）：第1题以细节定位为主（真题75%）；第2-4题细节题与推理题交替为主，可穿插1道词义猜测题（真题13/17年出现）或例证功能题或人物观点题；第5题以主旨标题/作者态度/推理判断收尾（真题66%）。5道题按文章行文顺序命制，考查层次由表及里递进。
3. 每篇最多1道是非判断题（"Which of the following is NOT true?"式），真题仅2010年出现过，非必需。

【题干要求】
真题题干以陈述补全型为主（真题87%），疑问句不超过1道（真题13%）。从下列真题句式中选用：
- 细节题："According to Paragraph N, ..."（真题最高频）/"According to the author, ..."（真题高频）/"What is true about ...?" / "Compared with ..., today's ..." / "One reason for ... is that ..."
- 推理/隐含题："It can be learned from Paragraph N that ..."（真题高频）/"It can be inferred that ..." / "It is implied in Paragraph N that ..." / "From the text we know that ..."
- 词义猜测题（如有）："The word \\"X\\" (Line N, Para. M) is closest in meaning to" / "Judging from the context, the phrase \\"X\\" (Line N, Para. M) most probably means" —— 必须标注真实的段号和该词在文章中的行号（自行数行，近似即可），X为文中原词原形
- 例证/数据功能题："... is mentioned to show ..." / "The statistics in Paragraph N are cited to ..." / "The example of ... illustrates ..."
- 人物观点题："According to [专家名], ..." / "[专家名] would agree that ..."
- 态度题："The author's attitude toward ... is ..." / "What does the author fear about ...?"
- 主旨/标题题："The most suitable title for this text would be ..." / "Which of the following would be the most appropriate title for the text?"（真题用could/would表示揣测，不用is/will）

【选项要求】
1. 四个选项语法结构平行（同一题内四项同构，如均为动词短语、均为名词短语或均为"would ..."结构），长度差不超过6词，避免正确答案因长度突出。
2. 正确答案写法（真题规律）：中等长度（约6-12词），使用概括性、上位层面的表述，不复现原文的具体细节词。改写手法：同义替换（真题最主流）、上位概念提取、数据转现象描述（如"23%晚点"→"晚点很常见"）、具体案例泛化、反向表述。不得照抄原文整句。
3. 干扰项必须基于文章信息设计（不可凭空捏造无关内容），手法从以下真题十类陷阱中选取（按真题出现频率排序）：
   偷换概念（最常用）、过度推断、无中生有、以偏概全、范围失当（过度概括或过度具体）、正反混淆、绝对化（only/never/all等）、张冠李戴（把A的特征安到B头上）、部分真实（文中提及但非答案要点）、因果倒置。
   每道干扰项题必须能指出它用的哪种手法，迷惑强度遵循题型分配中的难度要求。
4. 5道题的正确答案在A/B/C/D中尽量均衡分布，不得出现3道及以上连续相同答案。

【解析要求】
每题解析必须包含【定位原文】（指明段落并引用定位关键句）、【选项分析】（逐项说明对错原因及干扰项所用陷阱）、【陷阱类型】。

【目标单词】（尽量在题干或选项中自然复现部分目标单词，复现时同样必须使用其核心常用释义，不得使用生僻义或抽象引申义）
{', '.join(word_list)}{extra_section}

【输出JSON格式】
{{
  "questions": [
    {{
      "question": "题干内容",
      "options": {{"A": "选项A", "B": "选项B", "C": "选项C", "D": "选项D"}},
      "answer": "正确答案字母",
      "analysis": "解析内容"
    }}
  ]
}}"""
    return call_llm_json(prompt, config["temperature"], validator=_validate_qa)


def _missing_words(article: str, word_list: list[str]) -> list[str]:
    """返回未在文章中出现的目标单词（前缀匹配以容忍词形变化）"""
    text = article.lower()
    missing = []
    for w in word_list:
        lw = w.lower().strip()
        stem = lw if len(lw) <= 4 else lw[:max(4, len(lw) - 3)]
        if stem and stem not in text:
            missing.append(w)
    return missing


def generate_passage(work_dir, word_list, text_idx, config, tag="", retrieved=None):
    if retrieved is None and RAG_ENABLED and _RAG_AVAILABLE:
        try:
            retrieved = get_retriever().search(" ".join(word_list), top_k=RAG_TOP_K)
        except Exception as exc:
            print(f"{tag}    ⚠️ RAG 检索失败，回退无检索生成: {exc}", flush=True)
            retrieved = []
    retrieved = retrieved or []
    # 组内单词分两层：前WORDS_PER_TEXT个嵌入文章（保证文章自然），其余优先复现在题干/选项
    embed_words = word_list[:WORDS_PER_TEXT]
    extra_words = word_list[WORDS_PER_TEXT:]

    art_trans = load_json(work_dir, text_idx, "art_trans")
    if not art_trans:
        art_trans = gen_article_and_translation(embed_words, text_idx, config, retrieved=retrieved)
        save_json(work_dir, text_idx, "art_trans", art_trans)
        print(f"{tag}    📄 Text {text_idx} 文章 ✅", flush=True)
    else:
        print(f"{tag}    📄 Text {text_idx} 文章 ⏭️ (缓存)", flush=True)

    missing = _missing_words(art_trans.get("article", ""), embed_words)
    if missing:
        print(f"{tag}    ⚠️ Text {text_idx} 有{len(missing)}个目标单词未入文: {', '.join(missing[:8])}{'...' if len(missing) > 8 else ''}", flush=True)

    qa = load_json(work_dir, text_idx, "qa")
    if not qa:
        qa = gen_questions_and_analysis(art_trans["article"], embed_words, config, extra_words)
        save_json(work_dir, text_idx, "qa", qa)
        print(f"{tag}    ❓ Text {text_idx} 题目 ✅", flush=True)
    else:
        print(f"{tag}    ❓ Text {text_idx} 题目 ⏭️ (缓存)", flush=True)

    passage = {
        "article": art_trans.get("article", ""),
        "translation": art_trans.get("translation", ""),
        "questions": qa.get("questions", []),
        "references": art_trans.get("references", []),
        "retrieval": art_trans.get("retrieval", []),
    }
    if passage["references"]:
        print(f"{tag}    🔎 Text {text_idx} 参考: {'、'.join(passage['references'])}", flush=True)
    # 统计整组单词在"文章+题目"中的最终覆盖情况
    combined = passage["article"] + " " + json.dumps(passage["questions"], ensure_ascii=False)
    passage["uncovered"] = _missing_words(combined, word_list)
    return passage


# ===================== HTML 结构化解析 =====================
def _esc(text):
    return _html_mod.escape(text or "", quote=False)


def _bold(text):
    return re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)


def article_to_html(text):
    paras = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    return "\n".join(f"<p>{_bold(_esc(p))}</p>" for p in paras)


def translation_to_html(text):
    paras = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    return "\n".join(f'<p style="text-indent:2em;">{_bold(_esc(p))}</p>' for p in paras)


def questions_to_html(questions):
    parts = ['<ol class="q-list">']
    for q in questions:
        parts.append('<li class="q-item">')
        parts.append(f'<div class="q-stem">{_esc(q.get("question",""))}</div>')
        parts.append('<ul class="opt-list">')
        for letter in "ABCD":
            parts.append(f'<li><span class="opt-letter">{letter}.</span> {_esc(q.get("options",{}).get(letter,""))}</li>')
        parts.append("</ul></li>")
    parts.append("</ol>")
    return "\n".join(parts)


def analysis_to_html(questions):
    parts = ['<ol class="analysis-list">']
    for i, q in enumerate(questions, 1):
        ana = _bold(_esc(q.get("analysis", "")))
        ana = re.sub(r'【(定位原文|选项分析|陷阱类型)】', r'<b>【\1】</b>', ana)
        ana = ana.replace("\n", "<br>")
        parts.append(f'<li class="analysis-item"><div class="a-content"><span class="a-num">【答案】{q.get("answer","")}</span><br>{ana}</div></li>')
    parts.append("</ol>")
    return "\n".join(parts)


def _refs_html(passage):
    refs = passage.get("references") or []
    if not refs:
        return ""
    return f'<div class="refs">参考真题：{_esc("、".join(refs))}</div>'


# ===================== PDF 模板生成 =====================
def build_pdf_html(passage_results, all_words, config, uncovered=None):
    readings = "\n".join(
        f'<div class="passage-block"><h2 class="passage-title">Text {i}</h2>'
        f'{_refs_html(r)}'
        f'<div class="article">{article_to_html(r["article"])}</div>'
        f'<h3 class="questions-title">Questions</h3>'
        f'{questions_to_html(r["questions"])}</div><hr class="passage-divider">'
        for i, r in enumerate(passage_results, 1)
    )
    answers = "\n".join(
        f'<div class="answer-block"><h3 class="block-title text-success">Text {i} 答案与解析</h3>'
        f'{analysis_to_html(r["questions"])}</div>'
        for i, r in enumerate(passage_results, 1)
    )
    translations = "\n".join(
        f'<div class="translation-block"><h3 class="block-title text-purple">Text {i} 全文翻译</h3>'
        f'{translation_to_html(r["translation"])}</div>'
        for i, r in enumerate(passage_results, 1)
    )
    uncovered_block = ""
    if uncovered:
        covered_n = len(all_words) - len(uncovered)
        uncovered_block = (
            f'<div class="uncovered-section"><h2>今日单词覆盖情况</h2>'
            f'<p class="uncovered-meta">共 {len(all_words)} 词，文章与题目已覆盖 {covered_n} 词'
            f'（记忆薄弱的单词已优先安排进文章和题目）。'
            f'以下 {len(uncovered)} 词未能自然融入，可在墨墨中自行复习：</p>'
            f'<p class="uncovered-words">{_esc("，".join(uncovered))}</p></div>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
@page {{ size: A4; margin: 1.8cm 2cm; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Noto Serif CJK SC','Songti SC','SimSun',serif; font-size: 11pt; line-height: 1.9; color: #2c3e50; }}
.header {{ text-align: center; padding-bottom: 16px; border-bottom: 3px double #34495e; margin-bottom: 28px; }}
.header h1 {{ font-size: 19pt; color: #1a1a2e; margin: 0 0 6px 0; letter-spacing: 3px; }}
.header .meta {{ color: #7f8c8d; font-size: 9.5pt; }}
.passage-block {{ margin-bottom: 8px; }}
.passage-title {{ font-size: 14pt; color: #1a1a2e; border-left: 5px solid #3498db; padding-left: 12px; margin: 0 0 14px 0; }}
.refs {{ margin: -6px 0 12px 17px; color: #7f8c8d; font-size: 8.5pt; }}
.article p {{ margin: 0 0 10px 0; text-align: justify; text-indent: 2em; }}
.article strong {{ color: #c0392b; font-weight: 700; }}
.questions-title {{ font-size: 12pt; color: #1a1a2e; border-left: 5px solid #e67e22; padding-left: 12px; margin: 0 0 14px 0; }}
.q-list {{ list-style: none; padding-left: 0; counter-reset: q-counter; }}
.q-item {{ margin-bottom: 16px; page-break-inside: avoid; counter-increment: q-counter; }}
.q-item::before {{ content: counter(q-counter) ". "; font-weight: 600; color: #3498db; }}
.q-stem {{ font-weight: 500; margin-bottom: 6px; text-align: justify; display: inline; }}
.opt-list {{ list-style: none; padding-left: 28px; margin: 4px 0 0 0; }}
.opt-list li {{ margin-bottom: 4px; text-align: justify; }}
.opt-letter {{ font-weight: 600; color: #7f8c8d; display: inline-block; width: 1.8em; }}
.passage-divider {{ border: none; border-top: 1px dashed #d0d0d0; margin: 28px 0; }}
.answer-section {{ page-break-before: always; }}
.answer-section > h2 {{ font-size: 16pt; color: #1a1a2e; border-bottom: 3px double #34495e; padding-bottom: 10px; margin: 0 0 24px 0; }}
.block-title {{ font-size: 13pt; color: #1a1a2e; padding-left: 12px; margin: 0 0 10px 0; }}
.text-success {{ border-left: 5px solid #2ecc71; }}
.text-purple {{ border-left: 5px solid #9b59b6; }}
.analysis-list {{ list-style: none; padding-left: 24px; counter-reset: a-counter; }}
.analysis-item {{ margin-bottom: 14px; padding: 12px 16px; background: #fafafa; border-left: 3px solid #bdc3c7; border-radius: 0 6px 6px 0; counter-increment: a-counter; }}
.analysis-item::before {{ content: counter(a-counter) ". "; font-weight: 700; color: #d35400; }}
.a-num {{ font-weight: 700; color: #d35400; font-size: 11pt; display: block; margin-bottom: 6px; }}
.a-content {{ font-size: 10pt; line-height: 1.85; color: #34495e; text-align: justify; }}
.a-content b {{ color: #2c3e50; }}
.a-content strong {{ color: #c0392b; }}
.translation-section {{ page-break-before: always; }}
.translation-section > h2 {{ font-size: 16pt; color: #1a1a2e; border-bottom: 3px double #34495e; padding-bottom: 10px; margin: 0 0 24px 0; }}
.translation-block {{ margin-bottom: 24px; }}
.translation-block p {{ margin: 0 0 8px 0; text-align: justify; text-indent: 2em; }}
.translation-block strong {{ color: #8e44ad; }}
.uncovered-section {{ page-break-before: always; }}
.uncovered-section > h2 {{ font-size: 16pt; color: #1a1a2e; border-bottom: 3px double #34495e; padding-bottom: 10px; margin: 0 0 24px 0; }}
.uncovered-meta {{ color: #7f8c8d; margin-bottom: 12px; }}
.uncovered-words {{ line-height: 2.2; font-size: 11.5pt; color: #2c3e50; }}
.footer {{ text-align: center; margin-top: 36px; padding-top: 12px; border-top: 1px solid #eee; color: #bdc3c7; font-size: 8.5pt; }}
</style></head><body>
<div class="header">
    <h1>每日单词巩固阅读</h1>
    <div class="meta">日期：{TODAY} &nbsp;|&nbsp; 共 {len(all_words)} 个单词 &nbsp;|&nbsp; 难度：{config['name']}</div>
</div>
{readings}
<div class="answer-section"><h2>答案与解析</h2>{answers}</div>
<div class="translation-section"><h2>全文翻译</h2>{translations}</div>
{uncovered_block}
<div class="footer">由墨墨背单词 + AI 自动生成</div>
</body></html>"""


def html_to_pdf(html_str):
    return HTML(string=html_str).write_pdf()


# ===================== 邮件发送 =====================
def send_email(pdf_bytes, to_email, config):
    subject = f"每日单词巩固阅读 - {TODAY}（{config['name']}）"
    msg = MIMEMultipart()
    msg["From"] = formataddr((str(Header("墨墨单词助手", "utf-8")), SMTP_USER))
    msg["To"] = to_email
    msg["Subject"] = Header(subject, "utf-8")
    msg.attach(MIMEText("今日单词巩固阅读 PDF 已生成，请查看附件。", "plain", "utf-8"))

    att = MIMEBase("application", "pdf")
    att.set_payload(pdf_bytes)
    encoders.encode_base64(att)
    att.add_header("Content-Disposition", "attachment", filename=("utf-8", "", f"每日单词巩固阅读-{TODAY}.pdf"))
    msg.attach(att)

    for attempt in range(1, 4):
        try:
            if SMTP_PORT == 465:
                with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
                    smtp.login(SMTP_USER, SMTP_PASS)
                    smtp.sendmail(SMTP_USER, to_email, msg.as_string())
            else:  # 587等端口走STARTTLS
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as smtp:
                    smtp.starttls()
                    smtp.login(SMTP_USER, SMTP_PASS)
                    smtp.sendmail(SMTP_USER, to_email, msg.as_string())
            return
        except (smtplib.SMTPException, OSError) as e:
            if attempt == 3:
                raise RuntimeError(f"邮件发送失败（已重试3次）: {e}")
            print(f"⚠️ 邮件发送失败: {e}，{attempt * 10}s后重试（{attempt}/3）")
            time.sleep(attempt * 10)


# ===================== 单用户流程 =====================
def process_user(user) -> bool:
    """处理单个用户，返回是否成功（今日无单词视为成功）"""
    token = user["maimemo_token"]
    email = user["email"]
    difficulty = user.get("difficulty", 2)
    config = DIFFICULTY_CONFIG.get(difficulty, DIFFICULTY_CONFIG[2])
    tag = f"[{mask_email(email)}]"

    print(f"\n{'─'*60}")
    print(f"{tag} 🚀 开始处理 | 难度：{config['name']}")
    if RAG_ENABLED and _RAG_AVAILABLE:
        try:
            print(f"{tag} 🔎 RAG: {get_retriever().describe()}")
        except Exception as exc:
            print(f"{tag} ⚠️ RAG 初始化失败，回退无检索生成: {exc}")
    elif RAG_ENABLED:
        print(f"{tag} ⚠️ RAG 不可用，回退无检索生成: {_RAG_IMPORT_ERROR}")
    print(f"{'─'*60}")

    try:
        progress = get_today_progress(token)
        total = progress.get("total", 0)
        finished = progress.get("finished", 0)
        print(f"{tag} 📊 今日进度：{finished}/{total}")
    except Exception as e:
        print(f"{tag} ⚠️ 获取进度失败，将使用默认limit: {e}")
        total = 200

    try:
        items = get_today_items(token, limit=max(total, 1))
    except Exception as e:
        print(f"{tag} ❌ 获取单词失败: {e}")
        return False
    if not items:
        print(f"{tag} ℹ️ 今日无单词，跳过")
        return True

    records = {}
    try:
        records = query_study_records(token, [it["voc_spelling"] for it in items])
    except Exception as e:
        print(f"{tag} ⚠️ 获取学习记录失败，仅按当日反馈排序: {e}")

    words = sort_words_by_weakness(items, records)
    responses = [_effective_response(it, records.get(it["voc_spelling"].lower(), {}))
                 for it in items]
    n_forget = responses.count("FORGET")
    n_vague = responses.count("VAGUE")
    n_stick = sum(1 for it in items
                  if _has_tag(records.get(it["voc_spelling"].lower(), {}), "STICKING"))
    n_new = sum(1 for it in items if it.get("is_new"))
    print(f"{tag} ✅ 获取到 {len(words)} 个单词"
          f"（忘记{n_forget}｜模糊{n_vague}｜顽固{n_stick}｜新词{n_new}，薄弱词优先入文）")

    groups = split_into_groups(words)
    work_dir = tempfile.mkdtemp(prefix="momo_")
    try:
        n_workers = min(PASSAGE_WORKERS, len(groups))
        print(f"{tag} 📝 共 {len(groups)} 篇（每组{len(groups[0])}词：文章嵌入≤{WORDS_PER_TEXT}词，其余复现于题干/选项；{n_workers}并发生成）")
        results = [None] * len(groups)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(generate_passage, work_dir, group, idx + 1, config, tag): idx
                for idx, group in enumerate(groups)
            }
            for future in as_completed(futures):
                results[futures[future]] = future.result()

        uncovered = [w for r in results for w in r.get("uncovered", [])]
        print(f"{tag} 📊 单词覆盖：{len(words) - len(uncovered)}/{len(words)}"
              + (f"，未覆盖词将列入PDF末尾清单" if uncovered else ""))

        print(f"{tag} 📄 生成PDF...")
        html = build_pdf_html(results, words, config, uncovered)
        pdf = html_to_pdf(html)
        print(f"{tag} ✅ PDF生成完成 ({len(pdf)//1024}KB)")

        print(f"{tag} 📧 发送邮件...")
        send_email(pdf, email, config)
        print(f"{tag} ✅ 邮件发送成功！")
    except Exception as e:
        print(f"{tag} ❌ 处理失败: {e}")
        return False
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(f"{tag} 🏁 处理完成")
    return True


# ===================== 主流程 =====================
def check_config():
    required = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL",
                "SMTP_HOST", "SMTP_USER", "SMTP_PASS")
    missing = [name for name in required if not globals()[name]]
    if missing:
        print(f"❌ 缺少环境变量: {', '.join(missing)}")
        sys.exit(1)


def main():
    check_config()
    try:
        users = load_users()
    except (json.JSONDecodeError, TypeError) as e:
        print(f"❌ USERS 环境变量不是合法的JSON: {e}")
        sys.exit(1)
    if not users:
        print("❌ 未配置用户，请设置 USERS 环境变量或 MAIMEMO_TOKEN + EMAIL_TO")
        sys.exit(1)

    print(f"\n{'═'*60}")
    print(f"🚀 墨墨背单词 - 每日阅读生成器")
    print(f"📅 日期：{TODAY}")
    print(f"👥 用户数：{len(users)}")
    print(f"⚙️ 并发数：{MAX_WORKERS}")
    print(f"{'═'*60}")

    failed = []
    if len(users) == 1:
        if not process_user(users[0]):
            failed.append(users[0]["email"])
    else:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(process_user, u): u["email"] for u in users}
            for future in as_completed(futures):
                email = futures[future]
                try:
                    if not future.result():
                        failed.append(email)
                except Exception as e:
                    print(f"[{mask_email(email)}] ❌ 线程异常: {e}")
                    failed.append(email)

    print(f"\n{'═'*60}")
    if failed:
        print(f"❌ {len(failed)}/{len(users)} 个用户处理失败: {', '.join(mask_email(e) for e in failed)}")
        print(f"{'═'*60}\n")
        sys.exit(1)
    print("🎉 全部用户处理完成！")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()

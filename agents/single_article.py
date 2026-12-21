"""单篇报道解析与实时打分模块：支持 PDF / DOCX / TXT / 网页链接 / 直接粘贴正文。"""

import io
import re
from datetime import datetime
from typing import Dict, Optional, Tuple

import requests

from agents.extraction_agent import _mock_extract, _score_to_label, verify_quote
from agents.topic_agent import _heuristic_topic_name
from config.prompts import EXTRACTION_SYSTEM_PROMPT, TOPIC_NAMING_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import NewsDocument, ViewpointExtraction


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """从 PDF 二进制内容提取文本（依赖 pypdf）。"""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise ImportError("缺少 pypdf 依赖，请执行 pip install pypdf") from exc
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


def extract_text_from_docx(file_bytes: bytes) -> str:
    """从 DOCX 二进制内容提取段落文本（依赖 python-docx）。"""
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:
        raise ImportError("缺少 python-docx 依赖，请执行 pip install python-docx") from exc
    doc = Document(io.BytesIO(file_bytes))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paras)


def extract_text_from_txt(file_bytes: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return file_bytes.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore").strip()


def fetch_article_from_url(url: str, timeout: int = 15) -> Tuple[str, str]:
    """抓取网页报道标题与正文段落（过滤脚本/导航噪声）。"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(url.strip(), headers=headers, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    try:
        from bs4 import BeautifulSoup  # type: ignore
    except ImportError as exc:
        raise ImportError("缺少 beautifulsoup4 依赖，请执行 pip install beautifulsoup4") from exc

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
    article_root = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in article_root.find_all("p")
        if len(p.get_text(" ", strip=True)) >= 25
    ]
    content = "\n\n".join(paragraphs)
    if not content:
        content = re.sub(r"\s+", " ", article_root.get_text(" ", strip=True))
    return title[:180], content[:8000]


def score_single_article(
    title: str,
    content: str,
    source: str = "自定义期刊/媒体",
    target_entity: str = "中国经济",
    date_str: str = "",
    url: str = "",
    run_mode: str = "auto",
) -> Tuple[ViewpointExtraction, NewsDocument, Dict]:
    """按三层认知图式（主题→观点→目标级倾向）对单篇报道独立打分。"""
    clean_content = (content or "").strip()
    if len(clean_content) < 20:
        raise ValueError("文章正文过短（少于 20 个字符），无法完成可靠评分。")

    clean_date = (date_str or datetime.now().strftime("%Y-%m-%d")).strip()
    period = clean_date[:7] if re.match(r"\d{4}-\d{2}", clean_date) else datetime.now().strftime("%Y-%m")
    doc_id = f"CUSTOM_{datetime.now().strftime('%H%M%S')}"
    doc = NewsDocument(
        doc_id=doc_id,
        title=(title or clean_content[:40]).strip(),
        content=clean_content,
        source=(source or "自定义媒体").strip(),
        date=clean_date,
        period=period,
        url=url.strip(),
    )

    llm = DeepSeekClient(run_mode=run_mode)
    if llm.is_mock:
        tname, tdef = _heuristic_topic_name([], [doc.title, doc.content[:300]])
        ext = _mock_extract(doc, topic_id=99, topic_name=tname, target_entity=target_entity)
        meta = {
            "topic_definition": tdef,
            "is_mock": True,
            "calls": 0,
            "estimated_cost_rmb": 0.0,
        }
        return ext, doc, meta

    # 1) 主题判定
    topic_prompt = f"标题：{doc.title}\n正文摘要：{doc.content[:1500]}"
    try:
        t_res = llm.chat_json(TOPIC_NAMING_SYSTEM_PROMPT, topic_prompt, tier="strong")
        tname = str(t_res.get("topic_name", "")).strip() or "自定义议题"
        tdef = str(t_res.get("topic_definition", "")).strip()
    except Exception:
        tname, tdef = _heuristic_topic_name([], [doc.title, doc.content[:300]])

    # 2) 观点、视角、目标级情感与引句核验
    ext_prompt = (
        f"目标实体：{target_entity}\n"
        f"所属主题：{tname}\n"
        f"媒体来源：{doc.source} | 日期：{doc.date}\n"
        f"标题：{doc.title}\n"
        f"正文：\n{doc.content[:3500]}"
    )
    res = llm.chat_json(EXTRACTION_SYSTEM_PROMPT, ext_prompt, tier="fast")
    score = max(-1.0, min(1.0, float(res.get("sentiment_score", 0.0))))
    quote = str(res.get("evidence_quote", "")).strip()
    verified = verify_quote(quote, doc.content)

    if not verified:
        retry_prompt = (
            ext_prompt
            + "\n\n【校验提示】上一次 evidence_quote 未在原文中找到逐字匹配，请重新从正文中原封不动复制完整一句。"
        )
        res_retry = llm.chat_json(EXTRACTION_SYSTEM_PROMPT, retry_prompt, tier="fast")
        q_retry = str(res_retry.get("evidence_quote", "")).strip()
        if verify_quote(q_retry, doc.content):
            res = res_retry
            quote = q_retry
            verified = True
            score = max(-1.0, min(1.0, float(res.get("sentiment_score", score))))

    label = str(res.get("sentiment_label", _score_to_label(score))).lower()
    if label not in {"positive", "neutral", "negative"}:
        label = _score_to_label(score)

    ext = ViewpointExtraction(
        doc_id=doc.doc_id,
        is_relevant=bool(res.get("is_relevant", True)),
        topic_id=99,
        topic_name=tname,
        stance_holder=str(res.get("stance_holder", "媒体评论")).strip(),
        viewpoint=str(res.get("viewpoint", "")).strip(),
        sentiment_target=str(res.get("sentiment_target", target_entity)).strip(),
        sentiment_score=round(score, 3),
        sentiment_label=label,
        evidence_quote=quote,
        quote_verified=verified,
        period=doc.period,
        source=doc.source,
        title=doc.title,
    )
    meta = {
        "topic_definition": tdef,
        "is_mock": False,
        "calls": llm.usage.calls,
        "estimated_cost_rmb": round(llm.usage.estimated_cost_rmb, 4),
    }
    return ext, doc, meta

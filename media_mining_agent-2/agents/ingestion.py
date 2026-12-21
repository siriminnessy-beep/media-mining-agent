"""Node 1 & 2: 数据采集（CSV / GDELT DOC 2.0 API）、去重与语义相关性过滤。"""

import hashlib
import re
from typing import List

import pandas as pd
import requests

from config.prompts import FILTER_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import NewsDocument


def _to_period(date_str: str) -> str:
    m = re.match(r"(\d{4})[-/](\d{1,2})", str(date_str or ""))
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m_yr = re.match(r"(\d{4})", str(date_str or ""))
    return m_yr.group(1) if m_yr else "unknown"


def load_from_csv(csv_path: str) -> List[NewsDocument]:
    df = pd.read_csv(csv_path)
    required = {"title", "content"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}，至少需要 title 和 content。")

    docs: List[NewsDocument] = []
    seen_hashes = set()
    for idx, row in df.iterrows():
        title = str(row.get("title", "")).strip()
        content = str(row.get("content", "")).strip()
        if not content or content.lower() == "nan":
            continue
        sig = hashlib.md5(f"{title}::{content[:200]}".encode("utf-8")).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        date_str = str(row.get("date", "")).strip()
        docs.append(
            NewsDocument(
                doc_id=str(row.get("doc_id", f"DOC_{idx+1:04d}")),
                title=title,
                content=content,
                source=str(row.get("source", "unknown")).strip(),
                date=date_str,
                url=str(row.get("url", "")).strip(),
                period=_to_period(date_str),
            )
        )
    return docs


def fetch_from_gdelt(
    query: str,
    max_records: int = 50,
    start_date: str = "",
    end_date: str = "",
) -> List[NewsDocument]:
    """调用免费开放的 GDELT DOC 2.0 API 获取全球新闻元数据。"""
    params = {
        "query": query,
        "mode": "ArtList",
        "maxrecords": min(max_records, 250),
        "format": "json",
        "sort": "datedesc",
    }
    if start_date:
        params["startdatetime"] = start_date.replace("-", "") + "000000"
    if end_date:
        params["enddatetime"] = end_date.replace("-", "") + "235959"

    resp = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=20)
    resp.raise_for_status()
    articles = resp.json().get("articles", []) or []

    docs: List[NewsDocument] = []
    seen = set()
    for idx, art in enumerate(articles):
        url = art.get("url", "")
        if url in seen:
            continue
        seen.add(url)
        raw_date = str(art.get("seendate", ""))[:8]
        date_fmt = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}" if len(raw_date) == 8 else ""
        title = art.get("title", "").strip()
        if not title:
            continue
        docs.append(
            NewsDocument(
                doc_id=f"GDELT_{idx+1:04d}",
                title=title,
                content=title,  # GDELT ArtList 默认含标题，可扩展抓取正文
                source=art.get("domain", "gdelt"),
                date=date_fmt,
                url=url,
                period=_to_period(date_fmt),
            )
        )
    return docs


def _mock_is_relevant(doc: NewsDocument, target_entity: str) -> bool:
    text = f"{doc.title} {doc.content}".lower()
    # 剔除明显无关示例
    noise_markers = ["travel guide", "recipe", "tourist", "vacation", "餐厅", "菜谱", "旅游攻略"]
    if any(m in text for m in noise_markers):
        return False
    tokens = [t.strip().lower() for t in re.split(r"[\s,，/]+", target_entity) if t.strip()]
    base_hits = ["china", "chinese", "中国", "经济", "ev", "tariff", "新能源", "贸易", "芯片", "tech"]
    return any(tok in text for tok in tokens + base_hits)


def filter_relevant_docs(
    docs: List[NewsDocument],
    target_entity: str,
    llm: DeepSeekClient,
) -> List[NewsDocument]:
    kept: List[NewsDocument] = []
    for doc in docs:
        if llm.is_mock:
            if _mock_is_relevant(doc, target_entity):
                kept.append(doc)
            continue
        user_prompt = f"目标议题与实体：{target_entity}\n标题：{doc.title}\n正文：{doc.content[:1200]}"
        try:
            res = llm.chat_json(FILTER_SYSTEM_PROMPT, user_prompt, tier="fast")
            if res.get("is_relevant", False):
                kept.append(doc)
        except Exception:
            # 过滤异常时保守保留，避免误删
            kept.append(doc)
    return kept

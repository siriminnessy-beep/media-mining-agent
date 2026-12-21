"""Node 4: 观点、视角与目标级情感抽取 + evidence_quote 原文子串自动核验。"""

import re
from typing import Dict, List

from config.prompts import EXTRACTION_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import NewsDocument, TopicInfo, ViewpointExtraction


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def verify_quote(quote: str, content: str) -> bool:
    q = _normalize_ws(quote)
    c = _normalize_ws(content)
    if len(q) < 8:
        return False
    return q in c


def _score_to_label(score: float) -> str:
    if score >= 0.15:
        return "positive"
    if score <= -0.15:
        return "negative"
    return "neutral"


def _mock_extract(
    doc: NewsDocument,
    topic_id: int,
    topic_name: str,
    target_entity: str,
) -> ViewpointExtraction:
    text = f"{doc.title} {doc.content}".lower()
    pos_words = [
        "growth", "record", "lead", "surge", "resilient", "breakthrough",
        "opportunity", "expansion", "strong", "efficiency", "momentum",
        "增长", "领先", "突破", "机遇", "韧性", "强劲", "创新",
    ]
    neg_words = [
        "tariff", "risk", "slowdown", "concern", "overcapacity", "ban",
        "decoupling", "pressure", "decline", "friction", "uncertainty",
        "关税", "风险", "放缓", "担忧", "过剩", "限制", "脱钩", "压力", "下滑",
    ]
    pos_hits = sum(1 for w in pos_words if w in text)
    neg_hits = sum(1 for w in neg_words if w in text)
    raw = (pos_hits - neg_hits) / max(pos_hits + neg_hits, 2)
    score = round(max(-1.0, min(1.0, raw * 0.9)), 2)

    if any(w in text for w in ["ministry", "government", "beijing", "white house", "brussels", "官方", "政府"]):
        holder = "官方表态"
    elif any(w in text for w in ["ceo", "company", "firm", "automaker", "investor", "企业", "商界"]):
        holder = "商界/企业"
    elif any(w in text for w in ["analyst", "economist", "institute", "research", "智库", "学者"]):
        holder = "智库/学者"
    else:
        holder = "媒体评论"

    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", doc.content) if s.strip()]
    quote = sentences[0] if sentences else doc.content[:140]
    viewpoint = f"{holder}围绕{topic_name}指出：{doc.title[:32]}"

    return ViewpointExtraction(
        doc_id=doc.doc_id,
        is_relevant=True,
        topic_id=topic_id,
        topic_name=topic_name,
        stance_holder=holder,
        viewpoint=viewpoint,
        sentiment_target=target_entity,
        sentiment_score=score,
        sentiment_label=_score_to_label(score),
        evidence_quote=quote,
        quote_verified=verify_quote(quote, doc.content),
        period=doc.period,
        source=doc.source,
        title=doc.title,
    )


def run_extraction(
    docs: List[NewsDocument],
    topics: List[TopicInfo],
    doc_topic_map: Dict[str, int],
    target_entity: str,
    llm: DeepSeekClient,
) -> List[ViewpointExtraction]:
    topic_name_map = {t.topic_id: t.topic_name for t in topics}
    results: List[ViewpointExtraction] = []

    for doc in docs:
        tid = doc_topic_map.get(doc.doc_id, -1)
        tname = topic_name_map.get(tid, "未分类主题")

        if llm.is_mock:
            results.append(_mock_extract(doc, tid, tname, target_entity))
            continue

        user_prompt = (
            f"目标实体：{target_entity}\n"
            f"所属主题：{tname}\n"
            f"媒体来源：{doc.source} | 日期：{doc.date}\n"
            f"标题：{doc.title}\n"
            f"正文：\n{doc.content[:2200]}"
        )
        try:
            res = llm.chat_json(EXTRACTION_SYSTEM_PROMPT, user_prompt, tier="fast")
            score = float(res.get("sentiment_score", 0.0))
            score = max(-1.0, min(1.0, score))
            quote = str(res.get("evidence_quote", "")).strip()
            verified = verify_quote(quote, doc.content)
            # 若首次引句未通过原文核验，自动重试一次提醒逐字复制
            if not verified:
                retry_prompt = (
                    user_prompt
                    + "\n\n【校验提示】上一次 evidence_quote 未在原文中找到逐字匹配，请重新从正文中原封不动复制完整一句。"
                )
                res_retry = llm.chat_json(EXTRACTION_SYSTEM_PROMPT, retry_prompt, tier="fast")
                quote_retry = str(res_retry.get("evidence_quote", "")).strip()
                if verify_quote(quote_retry, doc.content):
                    res = res_retry
                    quote = quote_retry
                    verified = True
                    score = max(-1.0, min(1.0, float(res.get("sentiment_score", score))))

            label = str(res.get("sentiment_label", _score_to_label(score))).lower()
            if label not in {"positive", "neutral", "negative"}:
                label = _score_to_label(score)

            results.append(
                ViewpointExtraction(
                    doc_id=doc.doc_id,
                    is_relevant=bool(res.get("is_relevant", True)),
                    topic_id=tid,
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
            )
        except Exception:
            results.append(_mock_extract(doc, tid, tname, target_entity))
    return results

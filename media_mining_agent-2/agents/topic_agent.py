"""Node 3: 主题聚类（优先 BERTopic，无依赖时回退 TF-IDF + KMeans）与 Agent 动态命名。"""

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
try:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from config.prompts import TOPIC_NAMING_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import NewsDocument, TopicInfo


def _cluster_fallback_keywords(
    docs: List[NewsDocument], n_topics: int
) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    buckets = [
        ["ev", "solar", "battery", "green", "新能源", "光伏", "电池"],
        ["tariff", "trade", "supply", "decoupling", "关税", "贸易", "供应链"],
        ["chip", "ai", "tech", "huawei", "5g", "芯片", "科技", "华为"],
        ["gdp", "growth", "market", "stimulus", "bank", "增长", "市场", "金融"],
    ]
    doc_topic_map: Dict[str, int] = {}
    kw_map: Dict[int, List[str]] = {}
    for d in docs:
        txt = f"{d.title} {d.content}".lower()
        scores = [sum(1 for w in b if w in txt) for b in buckets]
        cid = int(np.argmax(scores)) if max(scores) > 0 else 0
        doc_topic_map[d.doc_id] = cid % max(1, n_topics)
    for cid in range(min(len(buckets), max(1, n_topics))):
        kw_map[cid] = buckets[cid][:5]
    return doc_topic_map, kw_map


def _cluster_with_tfidf(
    docs: List[NewsDocument], n_topics: int
) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    if not HAS_SKLEARN:
        return _cluster_fallback_keywords(docs, n_topics)
    texts = [f"{d.title} {d.content}" for d in docs]
    k = max(1, min(n_topics, len(docs)))
    if k == 1:
        vec = TfidfVectorizer(max_features=300, stop_words="english")
        X = vec.fit_transform(texts)
        terms = np.array(vec.get_feature_names_out())
        top_idx = np.asarray(X.sum(axis=0)).ravel().argsort()[::-1][:8]
        return {d.doc_id: 0 for d in docs}, {0: terms[top_idx].tolist()}

    vec = TfidfVectorizer(max_features=800, stop_words="english")
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())

    doc_topic_map: Dict[str, int] = {}
    keywords_map: Dict[int, List[str]] = {}
    for doc, lbl in zip(docs, labels):
        doc_topic_map[doc.doc_id] = int(lbl)
    for cid in range(k):
        center = km.cluster_centers_[cid]
        top_idx = center.argsort()[::-1][:8]
        keywords_map[cid] = terms[top_idx].tolist()
    return doc_topic_map, keywords_map


def _try_bertopic(
    docs: List[NewsDocument], n_topics: int
) -> Tuple[Dict[str, int], Dict[int, List[str]]]:
    from bertopic import BERTopic  # type: ignore

    texts = [f"{d.title}. {d.content}" for d in docs]
    model = BERTopic(nr_topics=n_topics, verbose=False)
    topics, _ = model.fit_transform(texts)
    doc_topic_map = {d.doc_id: int(t) for d, t in zip(docs, topics)}
    keywords_map: Dict[int, List[str]] = {}
    for tid in set(int(t) for t in topics):
        if tid == -1:
            keywords_map[-1] = ["outlier", "misc"]
        else:
            words = model.get_topic(tid) or []
            keywords_map[tid] = [w[0] for w in words[:8]]
    return doc_topic_map, keywords_map


def _heuristic_topic_name(keywords: List[str], sample_titles: List[str]) -> Tuple[str, str]:
    blob = (" ".join(keywords) + " " + " ".join(sample_titles)).lower()
    if any(k in blob for k in ["chip", "semiconductor", "huawei", "5g", "芯片", "半导体", "华为", "人工智能"]):
        return "科技竞争与创新", "围绕半导体、人工智能、5G 等关键技术领域的突破与博弈。"
    if any(k in blob for k in ["solar", "battery", "electric vehicle", "green transition", "新能源", "光伏", "电池"]):
        return "新能源与绿色产业", "关注电动车、光伏、动力电池及绿色转型的产能与竞争力。"
    if any(k in blob for k in ["tariff", "trade", "supply", "decoupling", "关税", "贸易", "供应链"]):
        return "贸易摩擦与供应链", "讨论关税壁垒、经贸协议与跨国供应链重构影响。"
    if any(k in blob for k in ["gdp", "growth", "market", "stimulus", "bank", "增长", "市场", "金融"]):
        return "宏观增长与市场预期", "聚焦 GDP 增速、消费复苏、刺激政策与国际资本评估。"
    top = ", ".join(keywords[:3]) if keywords else "综合议题"
    return f"综合议题（{top}）", f"由关键词 {top} 聚簇形成的媒体关注主题。"


def run_topic_modeling(
    docs: List[NewsDocument],
    n_topics: int,
    llm: DeepSeekClient,
) -> Tuple[List[TopicInfo], Dict[str, int]]:
    if not docs:
        return [], {}

    try:
        if len(docs) >= 15:
            doc_topic_map, keywords_map = _try_bertopic(docs, n_topics)
        else:
            doc_topic_map, keywords_map = _cluster_with_tfidf(docs, n_topics)
    except Exception:
        doc_topic_map, keywords_map = _cluster_with_tfidf(docs, n_topics)

    grouped_docs: Dict[int, List[NewsDocument]] = defaultdict(list)
    for d in docs:
        grouped_docs[doc_topic_map[d.doc_id]].append(d)

    topic_infos: List[TopicInfo] = []
    for cid, cdocs in sorted(grouped_docs.items(), key=lambda x: len(x[1]), reverse=True):
        keywords = keywords_map.get(cid, [])
        sample_titles = [d.title for d in cdocs[:5]]
        if llm.is_mock:
            tname, tdef = _heuristic_topic_name(keywords, sample_titles)
        else:
            user_prompt = (
                f"簇 ID：{cid}\n高频词：{', '.join(keywords)}\n代表标题：\n- "
                + "\n- ".join(sample_titles)
            )
            try:
                res = llm.chat_json(TOPIC_NAMING_SYSTEM_PROMPT, user_prompt, tier="strong")
                tname = str(res.get("topic_name", "")).strip() or f"主题 {cid}"
                tdef = str(res.get("topic_definition", "")).strip()
            except Exception:
                tname, tdef = _heuristic_topic_name(keywords, sample_titles)
        topic_infos.append(
            TopicInfo(
                topic_id=cid,
                topic_name=tname,
                topic_definition=tdef,
                keywords=keywords,
                doc_count=len(cdocs),
            )
        )
    return topic_infos, doc_topic_map

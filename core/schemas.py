"""Pydantic 数据结构定义：映射“主题—观点—倾向”三层认知图式。"""

from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class NewsDocument(BaseModel):
    doc_id: str
    title: str
    content: str
    source: str = "unknown"
    date: str = ""  # YYYY-MM-DD
    url: str = ""
    period: str = ""  # YYYY-MM or YYYY


class FilterResult(BaseModel):
    is_relevant: bool
    reason: str = ""


class TopicInfo(BaseModel):
    topic_id: int
    topic_name: str
    topic_definition: str
    keywords: List[str] = Field(default_factory=list)
    doc_count: int = 0


class ViewpointExtraction(BaseModel):
    doc_id: str
    is_relevant: bool = True
    topic_id: int = -1
    topic_name: str = ""
    stance_holder: str = "媒体评论"
    viewpoint: str = ""
    sentiment_target: str = ""
    sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    sentiment_label: Literal["positive", "neutral", "negative"] = "neutral"
    evidence_quote: str = ""
    quote_verified: bool = False
    period: str = ""
    source: str = ""
    title: str = ""


class AnomalyEvent(BaseModel):
    topic_id: int
    topic_name: str
    period: str
    period_mean_sentiment: float
    global_mean_sentiment: float
    delta: float
    doc_count: int
    attribution_summary: str = ""
    sub_perspectives: List[Dict[str, str]] = Field(default_factory=list)
    likely_drivers: List[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int, model: str) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        # 参考公开 API 计费量级的粗略估算（仅用于毕设成本对比参考，以官方账单为准）
        in_rate = 0.002 if "reasoner" not in model else 0.004
        out_rate = 0.008 if "reasoner" not in model else 0.016
        self.estimated_cost_rmb += (prompt_tokens / 1000.0) * in_rate + (
            completion_tokens / 1000.0
        ) * out_rate


class AgentState(TypedDict, total=False):
    run_id: str
    target_entity: str
    query: str
    mode: str  # csv | gdelt
    csv_path: str
    start_date: str
    end_date: str
    n_topics: int
    anomaly_threshold: float
    raw_docs: List[NewsDocument]
    filtered_docs: List[NewsDocument]
    topics: List[TopicInfo]
    doc_topic_map: Dict[str, int]
    extractions: List[ViewpointExtraction]
    anomalies: List[AnomalyEvent]
    stats_summary: Dict[str, Any]
    report_md: str
    usage: TokenUsage

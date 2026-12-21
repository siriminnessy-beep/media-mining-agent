"""Node 6: 确定性统计聚合 + 可溯源《媒体形象提取与分析报告》生成。"""

from typing import Any, Dict, List

import numpy as np

from config.prompts import SYNTHESIZER_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import AnomalyEvent, TopicInfo, ViewpointExtraction


def compute_stats_summary(
    topics: List[TopicInfo],
    extractions: List[ViewpointExtraction],
) -> Dict[str, Any]:
    if not extractions:
        return {"total_docs": 0, "global_sentiment": 0.0, "quote_verify_rate": 0.0, "topics": []}

    scores = [e.sentiment_score for e in extractions]
    pos = sum(1 for e in extractions if e.sentiment_label == "positive")
    neu = sum(1 for e in extractions if e.sentiment_label == "neutral")
    neg = sum(1 for e in extractions if e.sentiment_label == "negative")
    verified = sum(1 for e in extractions if e.quote_verified)

    topic_stats = []
    for t in topics:
        items = [e for e in extractions if e.topic_id == t.topic_id]
        if not items:
            continue
        topic_stats.append(
            {
                "topic_id": t.topic_id,
                "topic_name": t.topic_name,
                "topic_definition": t.topic_definition,
                "count": len(items),
                "mean_sentiment": round(float(np.mean([i.sentiment_score for i in items])), 3),
                "std_sentiment": round(float(np.std([i.sentiment_score for i in items])), 3),
                "sample_viewpoint": items[0].viewpoint,
                "sample_quote": items[0].evidence_quote[:160],
            }
        )

    return {
        "total_docs": len(extractions),
        "global_sentiment": round(float(np.mean(scores)), 3),
        "positive_count": pos,
        "neutral_count": neu,
        "negative_count": neg,
        "quote_verify_rate": round(verified / len(extractions), 4),
        "topics": topic_stats,
    }


def _mock_report(
    target_entity: str,
    stats: Dict[str, Any],
    anomalies: List[AnomalyEvent],
) -> str:
    lines = [
        f"# 媒体形象挖掘分析报告：{target_entity}",
        "",
        "## 1. 核心统计概览（数据库精确聚合）",
        f"- 有效分析样本：**{stats['total_docs']}** 篇",
        f"- 全局情感均值：**{stats['global_sentiment']:+.3f}**（正面 {stats.get('positive_count', 0)} / 中性 {stats.get('neutral_count', 0)} / 负面 {stats.get('negative_count', 0)}）",
        f"- 原文引句自动核验率：**{stats['quote_verify_rate']*100:.1f}%**",
        "",
        "## 2. 分主题观点与情感倾向",
    ]
    for ts in stats.get("topics", []):
        lines.extend(
            [
                f"### {ts['topic_name']}（{ts['count']} 篇，均值 {ts['mean_sentiment']:+.3f} ± {ts['std_sentiment']:.3f}）",
                f"- 边界定义：{ts['topic_definition']}",
                f"- 代表观点：{ts['sample_viewpoint']}",
                f"- 原文佐证：> {ts['sample_quote']}",
                "",
            ]
        )
    lines.append("## 3. 异常波动检测与下钻归因")
    if not anomalies:
        lines.append("- 当前阈值下未检测到显著时间窗口情感突跃。")
    else:
        for a in anomalies:
            lines.append(
                f"- **{a.period} · {a.topic_name}**（Δ={a.delta:+.3f}）：{a.attribution_summary}"
            )
            for drv in a.likely_drivers:
                lines.append(f"  - {drv}")
    lines.extend(
        [
            "",
            "## 4. 说明与局限",
            "- 本报告为 **离线演示模式（Mock）** 基于规则生成的结构化样例；填入 `DEEPSEEK_API_KEY` 后将自动调用 DeepSeek API 完成语义过滤、主题命名、目标级情感编码与深度归因。",
            "- 所有数值均由 SQLite + Pandas 计算注入，严禁大模型心算改写。",
        ]
    )
    return "\n".join(lines)


def synthesize_report(
    target_entity: str,
    stats: Dict[str, Any],
    anomalies: List[AnomalyEvent],
    llm: DeepSeekClient,
) -> str:
    if llm.is_mock or not stats.get("total_docs"):
        return _mock_report(target_entity, stats, anomalies)

    anomaly_text = "\n".join(
        [
            f"- {a.period} | {a.topic_name} | 均值={a.period_mean_sentiment:+.3f} (全局 {a.global_mean_sentiment:+.3f}, Δ={a.delta:+.3f}) | 归因：{a.attribution_summary}"
            for a in anomalies
        ]
    ) or "无显著异常波动。"

    user_prompt = (
        f"分析目标：{target_entity}\n"
        f"精确统计摘要：{stats}\n"
        f"异常归因列表：\n{anomaly_text}\n"
        "请严格引用上述统计数字撰写最终 Markdown 报告。"
    )
    try:
        return llm.chat_text(SYNTHESIZER_SYSTEM_PROMPT, user_prompt, tier="strong")
    except Exception:
        return _mock_report(target_entity, stats, anomalies)

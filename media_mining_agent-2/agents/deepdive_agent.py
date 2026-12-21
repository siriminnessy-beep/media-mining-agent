"""Node 5: 异常波动检测 + 条件触发二轮子视角拆解与事件归因。"""

from collections import defaultdict
from typing import Dict, List

import numpy as np

from config.prompts import ATTRIBUTION_SYSTEM_PROMPT
from core.llm_client import DeepSeekClient
from core.schemas import AnomalyEvent, ViewpointExtraction


def detect_and_attribute_anomalies(
    extractions: List[ViewpointExtraction],
    threshold: float,
    llm: DeepSeekClient,
) -> List[AnomalyEvent]:
    if not extractions:
        return []

    by_topic: Dict[int, List[ViewpointExtraction]] = defaultdict(list)
    for e in extractions:
        by_topic[e.topic_id].append(e)

    anomalies: List[AnomalyEvent] = []
    for tid, items in by_topic.items():
        if len(items) < 2:
            continue
        global_mean = float(np.mean([x.sentiment_score for x in items]))
        by_period: Dict[str, List[ViewpointExtraction]] = defaultdict(list)
        for x in items:
            by_period[x.period or "unknown"].append(x)

        for period, pitems in sorted(by_period.items()):
            p_mean = float(np.mean([x.sentiment_score for x in pitems]))
            delta = p_mean - global_mean
            if abs(delta) < threshold:
                continue

            tname = pitems[0].topic_name
            if llm.is_mock:
                direction = "显著转正" if delta > 0 else "显著转负"
                holders: Dict[str, List[ViewpointExtraction]] = defaultdict(list)
                for pi in pitems:
                    holders[pi.stance_holder].append(pi)
                sub_persp = [
                    {
                        "perspective": h,
                        "stance": f"平均倾向 {np.mean([x.sentiment_score for x in xs]):+.2f}",
                        "representative_view": xs[0].viewpoint,
                    }
                    for h, xs in holders.items()
                ]
                anomalies.append(
                    AnomalyEvent(
                        topic_id=tid,
                        topic_name=tname,
                        period=period,
                        period_mean_sentiment=round(p_mean, 3),
                        global_mean_sentiment=round(global_mean, 3),
                        delta=round(delta, 3),
                        doc_count=len(pitems),
                        attribution_summary=(
                            f"{period} 期间【{tname}】情感均值 {p_mean:+.2f}，较该主题全局均值 "
                            f"{global_mean:+.2f} {direction}（Δ={delta:+.2f}）。"
                        ),
                        sub_perspectives=sub_persp,
                        likely_drivers=[
                            f"代表报道聚焦：{pitems[0].title[:36]}",
                            "建议结合对应月份重大政策/峰会事件做人工交叉验证。",
                        ],
                    )
                )
            else:
                evidence_lines = [
                    f"- [{x.stance_holder} | {x.sentiment_score:+.2f}] {x.viewpoint}（引句：{x.evidence_quote[:120]}）"
                    for x in pitems[:10]
                ]
                user_prompt = (
                    f"主题：{tname}\n异常时间窗：{period}\n"
                    f"本期均值：{p_mean:+.3f} | 全局均值：{global_mean:+.3f} | 差值：{delta:+.3f} | 样本量：{len(pitems)}\n"
                    f"代表性观点与原文证据：\n" + "\n".join(evidence_lines)
                )
                try:
                    res = llm.chat_json(ATTRIBUTION_SYSTEM_PROMPT, user_prompt, tier="strong")
                    anomalies.append(
                        AnomalyEvent(
                            topic_id=tid,
                            topic_name=tname,
                            period=period,
                            period_mean_sentiment=round(p_mean, 3),
                            global_mean_sentiment=round(global_mean, 3),
                            delta=round(delta, 3),
                            doc_count=len(pitems),
                            attribution_summary=str(res.get("summary", "")).strip(),
                            sub_perspectives=res.get("sub_perspectives", []) or [],
                            likely_drivers=res.get("likely_drivers", []) or [],
                        )
                    )
                except Exception:
                    continue

    anomalies.sort(key=lambda a: abs(a.delta), reverse=True)
    return anomalies

"""LangGraph 有状态多智能体工作流编排（支持未安装 langgraph 时顺序降级运行）。"""

from datetime import datetime
from typing import Dict

from agents.deepdive_agent import detect_and_attribute_anomalies
from agents.extraction_agent import run_extraction
from agents.ingestion import fetch_from_gdelt, filter_relevant_docs, load_from_csv
from agents.synthesizer import compute_stats_summary, synthesize_report
from agents.topic_agent import run_topic_modeling
from core.llm_client import DeepSeekClient
from core.schemas import AgentState
from core.storage import MediaStorage


def run_pipeline(
    target_entity: str,
    mode: str = "csv",
    csv_path: str = "data/demo_news.csv",
    query: str = "China economy",
    start_date: str = "",
    end_date: str = "",
    n_topics: int = 4,
    anomaly_threshold: float = 0.25,
    max_records: int = 50,
    run_mode: str = "auto",
    db_path: str = "outputs/media_mining.db",
) -> AgentState:
    llm = DeepSeekClient(run_mode=run_mode)
    storage = MediaStorage(db_path=db_path)
    run_id = datetime.now().strftime("RUN_%Y%m%d_%H%M%S")

    initial_state: AgentState = {
        "run_id": run_id,
        "target_entity": target_entity,
        "mode": mode,
        "csv_path": csv_path,
        "query": query,
        "start_date": start_date,
        "end_date": end_date,
        "n_topics": n_topics,
        "anomaly_threshold": anomaly_threshold,
    }

    def node_ingest(state: AgentState) -> Dict:
        if state["mode"] == "gdelt":
            raw = fetch_from_gdelt(
                query=state["query"],
                max_records=max_records,
                start_date=state.get("start_date", ""),
                end_date=state.get("end_date", ""),
            )
        else:
            raw = load_from_csv(state["csv_path"])
        filtered = filter_relevant_docs(raw, state["target_entity"], llm)
        return {"raw_docs": raw, "filtered_docs": filtered}

    def node_topic(state: AgentState) -> Dict:
        topics, doc_topic_map = run_topic_modeling(
            state.get("filtered_docs", []), state["n_topics"], llm
        )
        return {"topics": topics, "doc_topic_map": doc_topic_map}

    def node_extract(state: AgentState) -> Dict:
        extractions = run_extraction(
            state.get("filtered_docs", []),
            state.get("topics", []),
            state.get("doc_topic_map", {}),
            state["target_entity"],
            llm,
        )
        return {"extractions": extractions}

    def node_deepdive(state: AgentState) -> Dict:
        anomalies = detect_and_attribute_anomalies(
            state.get("extractions", []), state["anomaly_threshold"], llm
        )
        return {"anomalies": anomalies}

    def node_synthesize(state: AgentState) -> Dict:
        stats = compute_stats_summary(
            state.get("topics", []), state.get("extractions", [])
        )
        report = synthesize_report(
            state["target_entity"], stats, state.get("anomalies", []), llm
        )
        return {"stats_summary": stats, "report_md": report, "usage": llm.usage}

    try:
        from langgraph.graph import END, StateGraph  # type: ignore

        wf = StateGraph(AgentState)
        wf.add_node("ingest", node_ingest)
        wf.add_node("topic", node_topic)
        wf.add_node("extract", node_extract)
        wf.add_node("deepdive", node_deepdive)
        wf.add_node("synthesize", node_synthesize)
        wf.set_entry_point("ingest")
        wf.add_edge("ingest", "topic")
        wf.add_edge("topic", "extract")
        wf.add_edge("extract", "deepdive")
        wf.add_edge("deepdive", "synthesize")
        wf.add_edge("synthesize", END)
        final_state = wf.compile().invoke(initial_state)
    except ImportError:
        state = dict(initial_state)
        for fn in (node_ingest, node_topic, node_extract, node_deepdive, node_synthesize):
            state.update(fn(state))  # type: ignore[arg-type]
        final_state = state  # type: ignore[assignment]

    storage.save_run(
        run_id=final_state["run_id"],
        target_entity=target_entity,
        mode=mode,
        is_mock=llm.is_mock,
        raw_docs=final_state.get("raw_docs", []),
        topics=final_state.get("topics", []),
        extractions=final_state.get("extractions", []),
        anomalies=final_state.get("anomalies", []),
        usage=llm.usage,
        report_md=final_state.get("report_md", ""),
    )
    return final_state

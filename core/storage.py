"""SQLite 持久化存储：保存运行批次、新闻、主题、抽取明细、异常归因与报告。"""

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

from core.schemas import AnomalyEvent, NewsDocument, TokenUsage, TopicInfo, ViewpointExtraction


class MediaStorage:
    def __init__(self, db_path: str = "outputs/media_mining.db") -> None:
        self.db_path = db_path
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_tables()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_tables(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT,
                    target_entity TEXT,
                    mode TEXT,
                    is_mock INTEGER,
                    doc_count INTEGER,
                    relevant_count INTEGER,
                    quote_verify_rate REAL,
                    token_calls INTEGER,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    estimated_cost_rmb REAL,
                    report_md TEXT
                );
                CREATE TABLE IF NOT EXISTS documents (
                    run_id TEXT,
                    doc_id TEXT,
                    title TEXT,
                    content TEXT,
                    source TEXT,
                    date TEXT,
                    period TEXT,
                    url TEXT,
                    PRIMARY KEY (run_id, doc_id)
                );
                CREATE TABLE IF NOT EXISTS topics (
                    run_id TEXT,
                    topic_id INTEGER,
                    topic_name TEXT,
                    topic_definition TEXT,
                    keywords_json TEXT,
                    doc_count INTEGER,
                    PRIMARY KEY (run_id, topic_id)
                );
                CREATE TABLE IF NOT EXISTS extractions (
                    run_id TEXT,
                    doc_id TEXT,
                    topic_id INTEGER,
                    topic_name TEXT,
                    stance_holder TEXT,
                    viewpoint TEXT,
                    sentiment_target TEXT,
                    sentiment_score REAL,
                    sentiment_label TEXT,
                    evidence_quote TEXT,
                    quote_verified INTEGER,
                    period TEXT,
                    source TEXT,
                    title TEXT,
                    PRIMARY KEY (run_id, doc_id)
                );
                CREATE TABLE IF NOT EXISTS anomalies (
                    run_id TEXT,
                    topic_id INTEGER,
                    topic_name TEXT,
                    period TEXT,
                    period_mean_sentiment REAL,
                    global_mean_sentiment REAL,
                    delta REAL,
                    doc_count INTEGER,
                    attribution_summary TEXT,
                    sub_perspectives_json TEXT,
                    likely_drivers_json TEXT
                );
                """
            )

    def save_run(
        self,
        run_id: str,
        target_entity: str,
        mode: str,
        is_mock: bool,
        raw_docs: List[NewsDocument],
        topics: List[TopicInfo],
        extractions: List[ViewpointExtraction],
        anomalies: List[AnomalyEvent],
        usage: TokenUsage,
        report_md: str,
    ) -> None:
        verify_rate = (
            sum(1 for e in extractions if e.quote_verified) / len(extractions)
            if extractions
            else 0.0
        )
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    datetime.now().isoformat(timespec="seconds"),
                    target_entity,
                    mode,
                    int(is_mock),
                    len(raw_docs),
                    len(extractions),
                    round(verify_rate, 4),
                    usage.calls,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    round(usage.estimated_cost_rmb, 4),
                    report_md,
                ),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?)",
                [
                    (run_id, d.doc_id, d.title, d.content, d.source, d.date, d.period, d.url)
                    for d in raw_docs
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO topics VALUES (?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        t.topic_id,
                        t.topic_name,
                        t.topic_definition,
                        json.dumps(t.keywords, ensure_ascii=False),
                        t.doc_count,
                    )
                    for t in topics
                ],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO extractions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        e.doc_id,
                        e.topic_id,
                        e.topic_name,
                        e.stance_holder,
                        e.viewpoint,
                        e.sentiment_target,
                        e.sentiment_score,
                        e.sentiment_label,
                        e.evidence_quote,
                        int(e.quote_verified),
                        e.period,
                        e.source,
                        e.title,
                    )
                    for e in extractions
                ],
            )
            conn.execute("DELETE FROM anomalies WHERE run_id = ?", (run_id,))
            conn.executemany(
                "INSERT INTO anomalies VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        a.topic_id,
                        a.topic_name,
                        a.period,
                        a.period_mean_sentiment,
                        a.global_mean_sentiment,
                        a.delta,
                        a.doc_count,
                        a.attribution_summary,
                        json.dumps(a.sub_perspectives, ensure_ascii=False),
                        json.dumps(a.likely_drivers, ensure_ascii=False),
                    )
                    for a in anomalies
                ],
            )

    def load_runs(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM runs ORDER BY created_at DESC", conn
            )

    def load_extractions(self, run_id: str) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM extractions WHERE run_id = ?", conn, params=(run_id,)
            )

    def load_topics(self, run_id: str) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM topics WHERE run_id = ? ORDER BY doc_count DESC",
                conn,
                params=(run_id,),
            )

    def load_anomalies(self, run_id: str) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM anomalies WHERE run_id = ? ORDER BY ABS(delta) DESC",
                conn,
                params=(run_id,),
            )
        rows: List[Dict[str, Any]] = []
        for _, r in df.iterrows():
            rows.append(
                {
                    "topic_id": int(r["topic_id"]),
                    "topic_name": r["topic_name"],
                    "period": r["period"],
                    "period_mean_sentiment": float(r["period_mean_sentiment"]),
                    "global_mean_sentiment": float(r["global_mean_sentiment"]),
                    "delta": float(r["delta"]),
                    "doc_count": int(r["doc_count"]),
                    "attribution_summary": r["attribution_summary"],
                    "sub_perspectives": json.loads(r["sub_perspectives_json"] or "[]"),
                    "likely_drivers": json.loads(r["likely_drivers_json"] or "[]"),
                }
            )
        return rows

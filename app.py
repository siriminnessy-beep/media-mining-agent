"""Streamlit 交互式媒体形象挖掘与动态归因看板（DeepSeek 驱动）。"""

import html
import os
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.single_article import (
    extract_text_from_docx,
    extract_text_from_pdf,
    extract_text_from_txt,
    fetch_article_from_url,
    score_single_article,
)
from core.graph import run_pipeline
from core.storage import MediaStorage

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="多智能体媒体形象挖掘系统", layout="wide")


def _bootstrap_secrets() -> None:
    """把 Streamlit Cloud 的 Secrets 注入环境变量，供核心模块通过 os.getenv 读取。

    - 本地开发：在项目根目录放 .env（load_dotenv 读取），不受影响；
    - 云端部署：在 Streamlit Cloud 控制台的 Secrets 文本框里填写 DEEPSEEK_API_KEY 等键；
    - 键名大小写不敏感（deepseek_api_key 与 DEEPSEEK_API_KEY 等价）。
    """
    try:
        secrets = dict(st.secrets)
    except Exception:
        return
    for key, value in secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(str(key).upper(), str(value))


_bootstrap_secrets()

APP_ACCESS_CODE = os.getenv("APP_ACCESS_CODE", "").strip()

st.title("基于多智能体的媒体形象挖掘与动态归因系统")
st.caption("认知图式三层框架（主题 → 观点 → 倾向）· DeepSeek 驱动 · 支持任意期刊/PDF/DOCX/链接实时打分")

# 可选访问口令：在 Secrets 中配置 APP_ACCESS_CODE 后生效；不配置则公开访问
if APP_ACCESS_CODE and not st.session_state.get("_access_granted"):
    _code = st.text_input("请输入访问口令", type="password")
    if _code and _code == APP_ACCESS_CODE:
        st.session_state["_access_granted"] = True
        st.rerun()
    elif _code:
        st.error("口令不正确。")
    else:
        st.info("本应用已设置访问口令，请输入后继续使用。")
    st.stop()

DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "outputs" / "media_mining.db"))
DEMO_CSV_PATH = str(BASE_DIR / "data" / "demo_news.csv")
storage = MediaStorage(db_path=DB_PATH)

with st.sidebar:
    st.header("批量运行配置")
    target_entity = st.text_input("目标实体 / 形象", value="中国经济")
    data_mode = st.radio("数据来源", ["演示 CSV (data/demo_news.csv)", "上传自定义 CSV", "GDELT 在线检索"])
    uploaded_file = None
    gdelt_query = "China economy"
    if data_mode == "上传自定义 CSV":
        uploaded_file = st.file_uploader("上传包含 title, content, source, date 的 CSV", type=["csv"])
    elif data_mode == "GDELT 在线检索":
        gdelt_query = st.text_input("GDELT 检索词", value="China economy")

    n_topics = st.slider("主题聚类数量", min_value=2, max_value=10, value=4)
    threshold = st.slider("异常波动触发阈值 |Δ|", min_value=0.05, max_value=0.60, value=0.25, step=0.05)
    run_mode = st.selectbox(
        "LLM 运行模式",
        ["auto", "live", "mock"],
        help="auto：检测到 DEEPSEEK_API_KEY 自动调用线上模型，否则走离线演示。",
    )
    run_btn = st.button("开始批量挖掘分析", type="primary", width="stretch")

if run_btn:
    csv_path = DEMO_CSV_PATH
    mode = "csv"
    if data_mode == "上传自定义 CSV":
        if not uploaded_file:
            st.warning("请先上传 CSV 文件。")
            st.stop()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(uploaded_file.getvalue())
            csv_path = tmp.name
    elif data_mode == "GDELT 在线检索":
        mode = "gdelt"

    with st.spinner("正在执行多智能体流水线（过滤 → 聚类 → 抽取 → 核验 → 异常归因 → 汇总）..."):
        state = run_pipeline(
            target_entity=target_entity,
            mode=mode,
            csv_path=csv_path,
            query=gdelt_query,
            n_topics=n_topics,
            anomaly_threshold=threshold,
            run_mode=run_mode,
            db_path=DB_PATH,
        )
    st.success(f"分析完成！批次 ID：{state['run_id']}")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "主题与情感图表",
    "异常下钻与归因",
    "观点证据明细表",
    "自动分析报告",
    "单篇报道 / 链接实时打分",
])

runs_df = storage.load_runs()
if not runs_df.empty:
    selected_run = st.sidebar.selectbox("查看历史运行批次", runs_df["run_id"].tolist())
    run_row = runs_df[runs_df["run_id"] == selected_run].iloc[0]
    ext_df = storage.load_extractions(selected_run)
    topic_df = storage.load_topics(selected_run)
    anomalies = storage.load_anomalies(selected_run)
else:
    selected_run, run_row, ext_df, topic_df, anomalies = None, None, pd.DataFrame(), pd.DataFrame(), []

with tab1:
    if run_row is None:
        st.info("点击左侧「开始批量挖掘分析」生成看板，或直接切到最后一个标签页体验「单篇报道/链接实时打分」。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("有效分析样本", int(run_row["relevant_count"]), f"原始 {int(run_row['doc_count'])} 篇")
        c2.metric("全局情感均值", f"{ext_df['sentiment_score'].mean():+.3f}" if not ext_df.empty else "0.000")
        c3.metric("原文引句核验率", f"{float(run_row['quote_verify_rate'])*100:.1f}%")
        c4.metric("API 估算费用", f"¥{float(run_row['estimated_cost_rmb']):.4f}", f"{'离线 Mock' if run_row['is_mock'] else 'DeepSeek Live'}")

        col_a, col_b = st.columns(2)
        if not ext_df.empty:
            heat = ext_df.groupby(["period", "topic_name"], as_index=False).size()
            fig_heat = px.bar(heat, x="period", y="size", color="topic_name", title="分主题报道热度分布")
            col_a.plotly_chart(fig_heat, width="stretch")

            fig_box = px.box(ext_df, x="topic_name", y="sentiment_score", color="topic_name", title="分主题目标情感箱线图")
            fig_box.add_hline(y=0, line_dash="dash", line_color="gray")
            col_b.plotly_chart(fig_box, width="stretch")

            st.subheader("主题定义表")
            st.dataframe(topic_df[["topic_id", "topic_name", "topic_definition", "doc_count"]], width="stretch")

with tab2:
    if not anomalies:
        st.info("当前批次或阈值下未检测到显著异常波动。")
    else:
        for a in anomalies:
            with st.expander(f"⚠️ {a['period']} · {a['topic_name']}（Δ={a['delta']:+.3f}，样本 {a['doc_count']} 篇）", expanded=True):
                st.write(a["attribution_summary"])
                if a["sub_perspectives"]:
                    st.write("**子视角拆解：**")
                    st.table(pd.DataFrame(a["sub_perspectives"]))
                if a["likely_drivers"]:
                    st.write("**潜在驱动因素：**")
                    for d in a["likely_drivers"]:
                        st.markdown(f"- {d}")

with tab3:
    if ext_df.empty:
        st.info("暂无批量抽取明细，请先在左侧启动分析。")
    else:
        all_sources = sorted(ext_df["source"].dropna().unique().tolist())
        sel_sources = st.multiselect("按期刊/媒体筛选（支持任意自定义来源）", all_sources, default=all_sources)
        view_df = ext_df[ext_df["source"].isin(sel_sources)] if sel_sources else ext_df
        st.dataframe(
            view_df[[
                "doc_id", "period", "source", "topic_name", "stance_holder",
                "viewpoint", "sentiment_score", "sentiment_label", "quote_verified", "evidence_quote"
            ]],
            width="stretch",
        )
        csv_bytes = view_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("导出抽取明细 CSV", data=csv_bytes, file_name=f"{selected_run}_extractions.csv", mime="text/csv")

with tab4:
    if run_row is None:
        st.info("暂无分析报告，请先在左侧启动分析。")
    else:
        st.markdown(run_row["report_md"])
        st.download_button(
            "下载分析报告 Markdown",
            data=str(run_row["report_md"]).encode("utf-8"),
            file_name=f"{selected_run}_report.md",
            mime="text/markdown",
        )

with tab5:
    st.subheader("任意期刊 / 单篇报道实时评分窗口")
    st.caption("不再局限于固定 4 家西方媒体——支持上传 PDF / DOCX / TXT、输入新闻网页链接或直接粘贴正文，按统一认知图式架构即时打分并核验引句。")

    col_meta1, col_meta2, col_meta3 = st.columns([1.2, 1.2, 0.8])
    custom_source = col_meta1.text_input("期刊 / 媒体名称", value="The Economist", key="single_src")
    custom_entity = col_meta2.text_input("评分目标实体", value=target_entity, key="single_ent")
    custom_date = col_meta3.text_input("发布日期", value=pd.Timestamp.now().strftime("%Y-%m-%d"), key="single_date")

    input_type = st.radio(
        "输入方式",
        ["上传文件 (PDF / DOCX / TXT)", "输入报道网页链接 (URL)", "直接粘贴正文"],
        horizontal=True,
    )

    art_title, art_content, art_url = "", "", ""
    if input_type == "上传文件 (PDF / DOCX / TXT)":
        up = st.file_uploader("选择任意一篇报道文件", type=["pdf", "docx", "txt"], key="single_file")
        if up is not None:
            raw_bytes = up.getvalue()
            art_title = os.path.splitext(up.name)[0]
            try:
                if up.name.lower().endswith(".pdf"):
                    art_content = extract_text_from_pdf(raw_bytes)
                elif up.name.lower().endswith(".docx"):
                    art_content = extract_text_from_docx(raw_bytes)
                else:
                    art_content = extract_text_from_txt(raw_bytes)
                st.success(f"已解析《{up.name}》，共 {len(art_content)} 字符。")
            except Exception as e:
                st.error(f"文件解析失败：{e}")
    elif input_type == "输入报道网页链接 (URL)":
        art_url = st.text_input("粘贴新闻网页链接（需可公开访问）", placeholder="https://...")
        if st.button("抓取网页正文"):
            if art_url.strip():
                try:
                    t, c = fetch_article_from_url(art_url)
                    st.session_state["fetched_title"] = t
                    st.session_state["fetched_content"] = c
                    st.success(f"抓取成功：{t}（{len(c)} 字符）")
                except Exception as e:
                    st.error(f"网页抓取失败（可能存在付费墙或反爬）：{e}。可改用复制正文或上传 PDF。")
        art_title = st.session_state.get("fetched_title", "")
        art_content = st.session_state.get("fetched_content", "")
    else:
        art_title = st.text_input("报道标题", key="paste_title")
        art_content = st.text_area("报道正文", height=200, key="paste_content")

    if st.button("按认知图式评分架构立即打分", type="primary"):
        if not art_content.strip():
            st.warning("请先上传文件、抓取链接或粘贴正文。")
        else:
            with st.spinner("Agent 正在进行主题归类、观点抽取、目标级打分与原文引句核验..."):
                try:
                    ext, doc, meta = score_single_article(
                        title=art_title,
                        content=art_content,
                        source=custom_source,
                        target_entity=custom_entity,
                        date_str=custom_date,
                        url=art_url,
                        run_mode=run_mode,
                    )
                    st.session_state["last_single_result"] = (ext, doc, meta)
                except Exception as e:
                    st.error(f"评分失败：{e}")

    if "last_single_result" in st.session_state:
        ext, doc, meta = st.session_state["last_single_result"]
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("归类主题", ext.topic_name)
        m2.metric("立场发出者", ext.stance_holder)
        m3.metric("目标情感倾向分", f"{ext.sentiment_score:+.3f}", ext.sentiment_label)
        m4.metric("原文引句核验", "✓ 通过" if ext.quote_verified else "⚠ 待人工复核")

        st.markdown(f"**核心观点摘要：** {ext.viewpoint}")
        st.markdown(f"**主题边界定义：** {meta.get('topic_definition', '')}")
        esc_full = html.escape(doc.content)
        esc_q = html.escape(ext.evidence_quote)
        if esc_q and esc_q in esc_full:
            highlighted = esc_full.replace(esc_q, f"<mark style='background:#FEF08A;padding:1px 3px;'>{esc_q}</mark>")
        else:
            highlighted = esc_full
        st.markdown("**原文证据高亮核验：**")
        st.markdown(f"<div style='background:#F8FAFC;padding:14px;border-radius:10px;line-height:1.7;max-height:280px;overflow-y:auto;'>{highlighted}</div>", unsafe_allow_html=True)

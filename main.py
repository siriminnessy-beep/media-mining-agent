"""CLI 命令行入口：适合批量实验、论文复现与快速验证。"""

import argparse
import os

from core.graph import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="基于多智能体的媒体形象挖掘系统（DeepSeek）")
    parser.add_argument("--entity", default="中国经济", help="目标分析实体/形象")
    parser.add_argument("--mode", choices=["csv", "gdelt"], default="csv", help="数据源模式")
    parser.add_argument("--csv", default="data/demo_news.csv", help="CSV 语料路径")
    parser.add_argument("--query", default="China economy", help="GDELT 在线检索关键词")
    parser.add_argument("--start-date", default="", help="开始日期 YYYY-MM-DD")
    parser.add_argument("--end-date", default="", help="结束日期 YYYY-MM-DD")
    parser.add_argument("--topics", type=int, default=4, help="主题聚类数目")
    parser.add_argument("--threshold", type=float, default=0.25, help="异常波动触发阈值")
    parser.add_argument("--max-records", type=int, default=50, help="GDELT 最大抓取篇数")
    parser.add_argument("--run-mode", choices=["auto", "live", "mock"], default="auto")
    parser.add_argument("--db", default="outputs/media_mining.db")
    args = parser.parse_args()

    state = run_pipeline(
        target_entity=args.entity,
        mode=args.mode,
        csv_path=args.csv,
        query=args.query,
        start_date=args.start_date,
        end_date=args.end_date,
        n_topics=args.topics,
        anomaly_threshold=args.threshold,
        max_records=args.max_records,
        run_mode=args.run_mode,
        db_path=args.db,
    )

    os.makedirs("outputs", exist_ok=True)
    report_path = f"outputs/{state['run_id']}_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(state.get("report_md", ""))

    stats = state.get("stats_summary", {})
    usage = state.get("usage")
    print(f"\n运行完成！Run ID: {state['run_id']}")
    print(f"原始语料: {len(state.get('raw_docs', []))} | 过滤保留: {len(state.get('filtered_docs', []))}")
    print(f"全局情感均值: {stats.get('global_sentiment', 0):+.3f} | 原文引句核验率: {stats.get('quote_verify_rate', 0)*100:.1f}%")
    print(f"检测到异常波动: {len(state.get('anomalies', []))} 处")
    if usage:
        print(f"Token 调用次数: {usage.calls} | 估算费用: ¥{usage.estimated_cost_rmb:.4f}")
    print(f"分析报告已保存至: {report_path}")


if __name__ == "__main__":
    main()

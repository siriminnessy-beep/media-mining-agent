# 基于多智能体的媒体形象挖掘系统（DeepSeek 版）

面向信息管理与信息系统本科毕业论文，基于 `Xu et al. (2021)` 的“主题—观点—倾向”认知图式构建的闭环多智能体媒体挖掘原型。

## 快速启动

1. **安装依赖**
```bash
pip install -r requirements.txt
```
（若需启用 `BERTopic` 神经主题模型，请取消 `requirements.txt` 中 `bertopic` 与 `sentence-transformers` 的注释并安装；未安装时系统自动平滑回退至 `TF-IDF + KMeans`。）

2. **配置 DeepSeek API**
```bash
cp .env.example .env
# 编辑 .env，填入你的 DEEPSEEK_API_KEY
```
- `DEEPSEEK_FAST_MODEL=deepseek-chat`（用于批量相关性过滤与观点抽取）
- `DEEPSEEK_STRONG_MODEL=deepseek-chat`（或设为 `deepseek-reasoner`，用于主题命名、异常归因与报告生成）
- **未填 API Key 时**，系统自动进入 **离线演示模式（Mock）**，零成本跑通全部流程与看板。

3. **命令行运行（CLI）**
```bash
python main.py --entity "中国经济" --mode csv --csv data/demo_news.csv
```
使用 GDELT 在线开放新闻检索：
```bash
python main.py --entity "中国新能源" --mode gdelt --query "China EV" --max-records 40
```

4. **启动 Streamlit 交互看板**
```bash
streamlit run app.py
```

5. **运行人机一致性与引句核验评估**
在 `eval/gold_sample_template.csv` 中填入人工精标数据后执行：
```bash
python eval/evaluate.py --gold eval/gold_sample_template.csv
```
输出准确率（Accuracy）、宏平均 F1（Macro-F1）、Cohen's Kappa 一致性系数及原文引句自动核验率。

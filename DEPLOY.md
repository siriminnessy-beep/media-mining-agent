# 部署到 Streamlit Community Cloud（share.streamlit.io）

本项目已按 Streamlit Community Cloud 的托管要求做好准备，按下面三步即可上线。

## 前置条件

- 一个 GitHub 账号（Streamlit Community Cloud 只接受 GitHub / GitLab / Bitbucket 仓库中的代码，无法直接上传本地文件夹）
- 用 GitHub 账号登录 <https://share.streamlit.io> 即可，无需额外注册
- 一个 DeepSeek API Key（可选：不填也能以离线 Mock 模式跑通全部流程）

## 第 1 步：把代码推送到 GitHub

在 GitHub 上新建一个空仓库（例如 `media-mining-agent`，**不要**勾选 Add a README / .gitignore，避免冲突），然后在项目目录执行：

```bash
cd media_mining_agent
git remote add origin https://github.com/<你的GitHub用户名>/media-mining-agent.git
git push -u origin main
```

> 本地仓库已初始化并完成首次提交。若想用 SSH，把地址换成 `git@github.com:<用户名>/media-mining-agent.git` 即可。

## 第 2 步：在 share.streamlit.io 创建应用

1. 打开 <https://share.streamlit.io>，用 GitHub 登录并授权。
2. 点击右上角 **Create app**（或 **Deploy an app**）。
3. 选择 **Deploy a public app from GitHub**，依次填写：
   - **Repository**：`<你的GitHub用户名>/media-mining-agent`
   - **Branch**：`main`
   - **Main file path**：`app.py`
4. 展开 **Advanced settings**（高级设置）：
   - **Python version**：选择 `3.12`（或 `3.13`）
   - **Secrets**：粘贴下面的内容，并把 Key 换成你自己的：

     ```toml
     DEEPSEEK_API_KEY = "sk-你的DeepSeek密钥"
     DEEPSEEK_BASE_URL = "https://api.deepseek.com"
     DEEPSEEK_FAST_MODEL = "deepseek-chat"
     DEEPSEEK_STRONG_MODEL = "deepseek-chat"
     LLM_TEMPERATURE = "0.2"

     # 可选：公开应用访问口令（不填则任何拿到链接的人都能使用，会消耗你的 API 额度）
     # APP_ACCESS_CODE = "自定义口令"
     ```

5. 点击 **Deploy**，等待 2–5 分钟完成依赖安装与启动。
6. 部署成功后会得到一个形如 `https://<应用名>.streamlit.app` 的公开链接，可直接分享。

> 跳过 Secrets 也能部署：应用会自动进入离线演示模式（Mock），零成本体验完整流程；之后可在 **Manage app → Settings → Secrets** 里随时补填并保存（保存即生效，无需重新部署）。

## 第 3 步：后续更新

```bash
git add -A && git commit -m "update"
git push
```

Streamlit Community Cloud 监听到 `main` 分支变更后会自动重新部署。

## 云端运行注意事项

| 事项 | 说明 |
| --- | --- |
| 数据持久化 | 历史运行批次保存在容器本地 SQLite（`outputs/media_mining.db`）。容器重启、休眠唤醒或重新部署后会清空，属于演示用途的正常行为。 |
| 免费额度休眠 | 免费应用长时间无人访问会进入休眠，再次打开时首次加载需要几十秒唤醒。 |
| API 费用 | 应用是公开的，任何访问者点击「开始批量挖掘分析」都会消耗你配置的 DeepSeek 额度。对外分享前建议在 Secrets 里设置 `APP_ACCESS_CODE` 访问口令。 |
| 单次运行耗时 | 线上模型模式下，每篇文章都会调用 DeepSeek 做过滤与观点抽取，12 篇演示数据约需数十秒；GDELT 最多抓取 50 篇，耗时更长，属于正常现象。 |
| 可选神经主题模型 | `requirements.txt` 默认未启用 BERTopic（体积大、首次加载慢，且免费套餐内存有限），系统会自动使用 TF-IDF + KMeans。云端不建议取消注释。 |
| 外部抓取 | GDELT API 与网页正文抓取均在云端发起；部分新闻站有付费墙或反爬，失败时请改用上传 PDF 或粘贴正文。 |

## 本地开发（与云端行为一致）

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # 填入 DEEPSEEK_API_KEY
streamlit run app.py
```

本地既可以用 `.env`（参考 `.env.example`），也可以用 `.streamlit/secrets.toml`，`app.py` 启动时会自动把 `st.secrets` 中的键注入环境变量。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title-light.svg" alt="FunctionFinance (Ei)" width="100%">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/agent-LangGraph-0E6E78">
  <img alt="CrewAI" src="https://img.shields.io/badge/multi--agent-CrewAI-0B1F3A">
  <img alt="Markets" src="https://img.shields.io/badge/markets-A%20%C2%B7%20HK%20%C2%B7%20US-F5B841">
</p>

**FunctionFinance** 是基于大语言模型的金融分析智能体，代号 **Ei**。它把行情、财务指标、公告等结构化数据和新闻、帖子等文本数据接入同一个对话入口：用中文或英文提一个问题，系统就会自动完成数据获取、分析和成文。本项目定位为投研辅助工具，不能替代专业意见。

```text
    ______                 __  _             _______
   / ____/_  ______  _____/ /_(_)___  ____  / ____(_)___  ____ _____  ________
  / /_  / / / / __ \/ ___/ __/ / __ \/ __ \/ /_  / / __ \/ __ `/ __ \/ ___/ _ \
 / __/ / /_/ / / / / /__/ /_/ / /_/ / / / / __/ / / / / / /_/ / / / / /__/  __/
/_/    \__,_/_/ /_/\___/\__/_/\____/_/ /_/_/   /_/_/ /_/\__,_/_/ /_/\___/\___/

                   Ei · LLM-powered financial analysis agent
───────────────────────────────────────────────────────────────────────────────
                          Welcome to Function Finance
                         Type \exit (or \结束) to quit

Please enter your username: alice
Hi alice! I'm Ei🙂, what can I help you?

You: 最新关于阿里巴巴的新闻有哪些？
calling data_acquisition...|  query: 阿里巴巴最新新闻 | latest_news: True | ...
```

## 核心功能

| 能力 | 说明 |
| --- | --- |
| **数据获取** | 查询实时行情、最新新闻（东方财富 + DuckDuckGo）和历史数据。历史数据请求会在 **42 个类别、267 个数据接口**中，经过关键词匹配、大模型筛选、语义检索和重排序，自动选出合适的接口并调用。 |
| **研报分析** | 由 CrewAI 多智能体分析师团队撰写宏观、行业和个股报告；复杂目标由总调度智能体拆解，再分派给对应的小组。 |
| **趋势预测** | 自动截取实时行情图，由具备读图能力的模型从技术面或行为金融角度研判，给出买入 / 持有 / 卖出建议及置信度。 |
| **智能选股** | 两种决策机制：资深专家综合两位分析师的意见做裁决，或两位分析师多轮辩论直至达成共识。 |
| **研究团队** | 监督者模式的层级式多智能体：总监督者调度研究组（网页搜索、新闻、网页阅读、行情数据）和写作组（制图、撰写 Markdown 报告），报告和图表保存在 `output/supervisor/`。 |
| **长期记忆** | 在多次对话中积累每位用户的画像（财务属性与行为偏差），据此给出个性化建议。 |

## 技术架构

- **编排**：[LangChain](https://github.com/langchain-ai/langchain)、[LangGraph](https://github.com/langchain-ai/langgraph)、[CrewAI](https://github.com/crewAIInc/crewAI)
- **模型**：任意 OpenAI 兼容网关，在 `config.ini` 中配置（已验证 `gemini-3.5-flash` 与 `qwen3.7-text-embedding`）
- **数据**：[AkShare](https://github.com/akfamily/akshare)、yfinance，以及仓库内面向中外财经网站的爬虫
- **存储**：FAISS（对话记忆）、MongoDB（数据接口目录）

## 快速开始

**1. 克隆并安装**（Python 3.11，使用 [uv](https://github.com/astral-sh/uv)）：

```bash
git clone https://github.com/yyveggie/Function-Finance.git
cd Function-Finance
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m nltk.downloader wordnet          # 关键词匹配需要
.venv/bin/python -m playwright install chromium      # 趋势预测截图需要
```

**2. 配置。** 在项目根目录新建 `config.ini`。该文件已被 git 忽略，切勿提交真实密钥。`config_loader.py` 读取的每个配置段都必须存在（用不到的服务商填占位值即可），真正起作用的是：

```ini
[OPENAI]
API_KEY = <你的网关 key>
BASE_URL = https://<你的 OpenAI 兼容网关>/v1
GPT4O = gemini-3.5-flash
GPT4 = gemini-3.5-flash
GPT35 = gemini-3.5-flash

[EMBEDDING]
OPENAI_EMBEDDING = qwen3.7-text-embedding
```

**3. 把数据接口目录导入本地 MongoDB**（历史数据查询需要）：

```bash
.venv/bin/python apis/save_to_mongodb.py
```

**4. 运行：**

```bash
.venv/bin/python app.py
```

## 项目结构

```text
FunctionFinance/
├── app.py                 # 入口：Agent 图与工具注册
├── config_loader.py       # 从 config.ini 读取 API Key 和模型名
├── config.py              # 爬虫共用的查询解析配置
├── config.ini             # 本地密钥（已被 git 忽略）
├── assets/                # README 标题图（浅色 / 深色主题）
│
├── scheduler/             # Agent 的各个工具：预测、数据获取、研报、选股
├── apis/                  # 数据函数目录（AkShare 封装 + interface.json 元数据）
├── crawler/               # 新闻、帖子、公告、行情等爬虫
├── crawler_classifier/    # 按数据类别组织爬虫
├── web_search/            # 网页抓取、SearXNG 搜索与 RAG 工具
├── proxy_pool/            # 爬虫用代理 IP 池
├── fake_headers/          # 内置的随机请求头生成库
├── data_connection/       # MongoDB 访问、数据上传与导出脚本
│
├── data/                  # 非代码数据
│   ├── category_files/    # config.py 使用的分类与股票列表
│   ├── reference/         # 股票列表、标普 100
│   ├── prompts/           # CrewAI 中文提示词（cn.json）
│   ├── stock_data/        # 行情 CSV 快照
│   └── news/              # 新闻数据集
├── research/              # 未被 app.py 使用的实验代码
│   ├── behavioral_value_indicators/
│   └── query_parse/
└── scripts/               # 一次性工具脚本
```

flashrank 模型、行情截图等本地缓存位于 `.cache/`，查询结果保存在 `output/`，两者都已被 git 忽略。

## 注意事项

- 仅供学习与研究，本项目产生的任何内容都不构成投资建议。
- 妥善保管 API Key，切勿上传到公开代码库。

## License

[MIT](LICENSE)

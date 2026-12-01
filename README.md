<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title-light.svg" alt="FunctionFinance (Ei)" width="100%">
  </picture>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/agent-LangGraph-0E6E78">
  <img alt="CrewAI" src="https://img.shields.io/badge/multi--agent-CrewAI-0B1F3A">
  <img alt="Markets" src="https://img.shields.io/badge/markets-A%20%C2%B7%20HK%20%C2%B7%20US-F5B841">
</p>

**FunctionFinance** is a financial analysis agent built on large language models, codenamed **Ei**. It wires together quantitative data (prices, ratios, filings) and text sources (news, posts) behind a single conversational entry point, so a question in plain English or Chinese becomes data retrieval, analysis and a written answer. It is a research tool, not a substitute for professional advice.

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

You: What's the latest news about Alibaba?
calling data_acquisition...|  query: Alibaba latest news | latest_news: True | ...
```

## Core features

| Capability | What it does |
| --- | --- |
| **Data acquisition** | Latest quotes, latest news (Eastmoney + DuckDuckGo) and historical data. Historical requests are matched against a catalog of **267 data functions in 42 categories** through keyword matching, LLM filtering, semantic search and reranking, then called automatically. |
| **Report analysis** | Macro, industry and single-stock reports written by CrewAI teams of specialist analyst agents; complex objectives are broken down by an orchestrator and dispatched to the right team. |
| **Trend forecast** | Captures a live price chart and has a vision model read it from a technical or behavioral-finance angle, returning buy / hold / sell with a confidence level. |
| **Stock selection** | Two decision modes: a senior agent weighing two experts' views, or two analyst agents debating until they reach consensus. |
| **Research team** | A hierarchical multi-agent team in the supervisor pattern: a top supervisor directs a research team (web search, news, web pages, market data) and a writing team (charts and a Markdown report). The report and charts are saved under `output/supervisor/`. |
| **Long-term memory** | Builds a profile of each user (financial attributes and behavioral biases) across conversations and tailors answers to it. |

## Tech stack

- **Orchestration**: [LangChain](https://github.com/langchain-ai/langchain), [LangGraph](https://github.com/langchain-ai/langgraph), [CrewAI](https://github.com/crewAIInc/crewAI)
- **Models**: any OpenAI-compatible gateway, configured in `config.ini` (tested with `gemini-3.5-flash` and `qwen3.7-text-embedding`)
- **Data**: [AkShare](https://github.com/akfamily/akshare), yfinance, in-repo crawlers for Chinese and global financial sites
- **Storage**: FAISS (conversation memory), MongoDB (data-function catalog)

## Quick start

**1. Clone and install** (Python 3.11, using [uv](https://github.com/astral-sh/uv)):

```bash
git clone https://github.com/yyveggie/Function-Finance.git
cd Function-Finance
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m nltk.downloader wordnet          # used by keyword matching
.venv/bin/python -m playwright install chromium      # used by trend forecasts
```

**2. Configure.** Create `config.ini` in the project root. It is gitignored; never commit real keys. `config_loader.py` expects every section it reads to exist (placeholder values are fine for providers you don't use). The ones that matter are:

```ini
[OPENAI]
API_KEY = <your-gateway-key>
BASE_URL = https://<your-openai-compatible-gateway>/v1
GPT4O = gemini-3.5-flash
GPT4 = gemini-3.5-flash
GPT35 = gemini-3.5-flash

[EMBEDDING]
OPENAI_EMBEDDING = qwen3.7-text-embedding
```

**3. Load the data-function catalog** into a local MongoDB (needed for historical data):

```bash
.venv/bin/python apis/save_to_mongodb.py
```

**4. Run:**

```bash
.venv/bin/python app.py
```

## Project layout

```text
FunctionFinance/
├── app.py                 # Entry point: agent graph and tool registration
├── config_loader.py       # Reads API keys and model names from config.ini
├── config.py              # Query-parsing config shared by the crawlers
├── config.ini             # Local secrets (gitignored)
├── assets/                # README title (light / dark theme)
│
├── scheduler/             # The agent's tools: forecast, data, reports, stock selection
├── apis/                  # Data-function catalog (AkShare wrappers + interface.json metadata)
├── crawler/               # Scrapers for news, posts, filings, quotes, ...
├── crawler_classifier/    # Groups crawlers by data category
├── web_search/            # Page scraping, SearXNG search and RAG helpers
├── proxy_pool/            # Proxy IPs for the crawlers
├── fake_headers/          # Vendored random request-header generator
├── data_connection/       # MongoDB access, data upload and export scripts
│
├── data/                  # Non-code data
│   ├── category_files/    # Category and stock-list lookups used by config.py
│   ├── reference/         # Stock lists, S&P 100
│   ├── prompts/           # Chinese CrewAI prompt translations (cn.json)
│   ├── stock_data/        # Price CSV snapshots
│   └── news/              # News datasets
├── research/              # Experiments not used by app.py
│   ├── behavioral_value_indicators/
│   └── query_parse/
└── scripts/               # One-off utility scripts
```

Local caches (flashrank models, chart screenshots) live in `.cache/`, and saved query results in `output/`; both are gitignored.

## Disclaimer

- For learning and research only. Nothing produced by this project is investment advice.
- Keep API keys out of public repositories.

## License

[MIT](LICENSE)

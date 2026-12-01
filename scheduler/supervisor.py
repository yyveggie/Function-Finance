"""层级式多智能体研究团队（监督者模式，LangGraph hierarchical agent teams）。

    总监督者
    ├── ResearchTeam（组长 + Searcher / WebScraper / DataAnalyst）
    └── WritingTeam （组长 + NoteTaker / DocWriter / ChartGenerator）

每个监督者用结构化输出选择下一个执行者或 FINISH；组员是带工具的 tools 智能体。
大纲、报告、图表保存在 output/supervisor/<运行时间>/，run() 返回最终报告和文件列表。

与原教程版的区别：
- 研究组原依赖的 crawler_classifier.crawler_function_calling 已不存在，改用项目现有能力：
  DuckDuckGo 网页搜索、东方财富 + DuckDuckGo 新闻、网页正文提取、267 个数据接口查询。
- 原图表组让模型写 Python 代码并在本机执行（PythonREPL）。研究组会把网页内容读进上下文，
  网页中的指令可能诱导模型写出恶意代码，因此改为只接收数据、只能画折线图/柱状图的固定工具。
- 函数调用从旧的 functions 改为 tools（Gemini 等模型不返回 function_call）。
"""
import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import asyncio
import concurrent.futures
import functools
import operator
import os
import traceback
from datetime import datetime
from pathlib import Path
from typing import Annotated, List, Optional, TypedDict

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph

from scheduler.llm import gateway_chat

OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output" / "supervisor"
TOP_RECURSION_LIMIT = 30      # 总监督者层面的最大步数
TEAM_RECURSION_LIMIT = 20     # 每次进入一个小组时，组内的最大步数
WORKER_MAX_ITERATIONS = 6     # 每个组员一次最多调用几轮工具
TOOL_OUTPUT_LIMIT = 6000      # 单次工具返回给模型的最大字符数
MAX_CALLS_PER_WORKER = 2      # 一次小组任务中，同一组员（或同一小组）最多被派活几次，防止监督者原地打转
HANDOFF_LIMIT = 20000         # 交给下一个小组的上下文最大字符数


def _truncate(text, limit: int = TOOL_OUTPUT_LIMIT) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f"\n...[truncated, {len(text)} chars in total]"


def _run_async(coro):
    """在同步工具里运行协程：当前线程已有事件循环时放到新线程里跑。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------- 研究组工具
@tool
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Returns the titles, URLs and snippets of the top results."""
    try:
        from ddgs import DDGS
        results = DDGS().text(query, max_results=8) or []
    except Exception as e:
        return f"Web search failed: {type(e).__name__}: {e}"
    if not results:
        return "No results."
    return _truncate("\n\n".join(
        f"[{i}] {r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}" for i, r in enumerate(results, 1)
    ))


@tool
def latest_news(keyword: str) -> str:
    """Get the latest financial news about a company, stock code or topic (Eastmoney + DuckDuckGo News), e.g. '阿里巴巴'."""
    try:
        from scheduler import web_scrape
        return _truncate(_run_async(web_scrape.run(keyword)))
    except Exception as e:
        return f"News search failed: {type(e).__name__}: {e}"


@tool
def scrape_webpage(url: str) -> str:
    """Download a web page and return its main text. Use it on URLs found by web_search or latest_news."""
    try:
        from trafilatura import extract, fetch_url
        html = fetch_url(url)
        text = extract(html) if html else None
    except Exception as e:
        return f"Failed to read {url}: {type(e).__name__}: {e}"
    return _truncate(text) if text else f"Could not extract text from {url}"


@tool
def financial_data(query: str) -> str:
    """Query structured market and financial data for A-share, Hong Kong and US stocks in natural language:
    historical prices, financial statements, shareholders, fund flows, margin trading, etc.
    Example: '贵州茅台（600519）最近一个月的日线行情'."""
    try:
        from scheduler import historical_data_retrieval
        return _truncate(_run_async(historical_data_retrieval.run(query)))
    except Exception as e:
        return f"Financial data query failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- 写作组工具（限定在本次运行的目录内）
def _writing_tools(workdir: Path):
    root = workdir.resolve()

    def resolve(file_name: str) -> Path:
        path = (root / file_name).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"file_name must stay inside the working directory: {file_name}")
        return path

    @tool
    def create_outline(
        points: Annotated[List[str], "List of main points or sections."],
        file_name: Annotated[str, "File name for the outline, e.g. 'outline.md'."],
    ) -> str:
        """Create and save an outline."""
        try:
            resolve(file_name).write_text("".join(f"{i}. {p}\n" for i, p in enumerate(points, 1)), encoding="utf-8")
            return f"Outline saved to {file_name}"
        except Exception as e:
            return f"Error: {e}"

    @tool
    def read_document(
        file_name: Annotated[str, "Name of the file to read."],
        start: Annotated[Optional[int], "The start line. Default is 0."] = None,
        end: Annotated[Optional[int], "The end line. Default is the end of the file."] = None,
    ) -> str:
        """Read the specified document."""
        try:
            lines = resolve(file_name).read_text(encoding="utf-8").splitlines()
            return _truncate("\n".join(lines[start or 0:end]))
        except Exception as e:
            return f"Error: {e}"

    @tool
    def write_document(
        content: Annotated[str, "Text content to be written into the document."],
        file_name: Annotated[str, "File name for the document, e.g. 'report.md'."],
    ) -> str:
        """Create and save a text document (Markdown recommended)."""
        try:
            resolve(file_name).write_text(content, encoding="utf-8")
            return f"Document saved to {file_name}"
        except Exception as e:
            return f"Error: {e}"

    @tool
    def edit_document(
        file_name: Annotated[str, "Name of the document to be edited."],
        line_numbers: Annotated[List[int], "1-indexed line numbers where each text is inserted."],
        texts: Annotated[List[str], "Texts to insert; texts[i] is inserted at line_numbers[i]."],
    ) -> str:
        """Edit a document by inserting text at specific line numbers."""
        try:
            if len(line_numbers) != len(texts):
                return "Error: line_numbers and texts must have the same length."
            path = resolve(file_name)
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            for line_number, text in sorted(zip(line_numbers, texts), reverse=True):
                if not 1 <= line_number <= len(lines) + 1:
                    return f"Error: line number {line_number} is out of range."
                lines.insert(line_number - 1, text + "\n")
            path.write_text("".join(lines), encoding="utf-8")
            return f"Document edited and saved to {file_name}"
        except Exception as e:
            return f"Error: {e}"

    @tool
    def plot_chart(
        title: Annotated[str, "Chart title."],
        labels: Annotated[List[str], "X-axis labels, e.g. dates."],
        series_names: Annotated[List[str], "Name of each data series."],
        series_values: Annotated[List[List[float]], "Values of each series; each list has the same length as labels."],
        file_name: Annotated[str, "PNG file name, e.g. 'price_trend.png'."],
        kind: Annotated[str, "'line' or 'bar'."] = "line",
    ) -> str:
        """Draw a line or bar chart from numeric data and save it as a PNG image in the working directory."""
        try:
            if len(series_names) != len(series_values) or any(len(v) != len(labels) for v in series_values):
                return "Error: series_names/series_values/labels lengths do not match."
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "STHeiti",
                                               "Arial Unicode MS", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            path = resolve(file_name if file_name.lower().endswith(".png") else file_name + ".png")
            fig, ax = plt.subplots(figsize=(10, 5))
            x = range(len(labels))
            if kind == "bar":
                width = 0.8 / max(len(series_values), 1)
                for i, (name, values) in enumerate(zip(series_names, series_values)):
                    ax.bar([xi + i * width for xi in x], values, width=width, label=name)
            else:
                for name, values in zip(series_names, series_values):
                    ax.plot(list(x), values, marker="o", markersize=3, label=name)
            step = max(1, len(labels) // 12)
            ax.set_xticks(list(x)[::step])
            ax.set_xticklabels(labels[::step], rotation=45, ha="right")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            if len(series_names) > 1:
                ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
            return f"Chart saved to {path.name}"
        except Exception as e:
            return f"Error: {e}"

    return create_outline, read_document, write_document, edit_document, plot_chart


# ---------------------------------------------------------------- 构件：组员、监督者
def _create_worker(llm, tools: list, system_prompt: str) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt
         + "\nWork autonomously according to your specialty, using the tools available to you."
         " Do not ask for clarification. Your teammates (and other teams) work on the same task with their own specialties."
         " When you finish, reply with a concise summary of what you found or produced."
         f" Today is {datetime.now():%Y-%m-%d}; resolve relative dates and missing years against it."),
        MessagesPlaceholder(variable_name="messages"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, max_iterations=WORKER_MAX_ITERATIONS, handle_parsing_errors=True)


def _worker_node(state, agent, name: str, log: Optional[list] = None):
    print(f"  [research_team] {name} is working...")
    try:
        output = agent.invoke(state)["output"]
    except Exception as e:
        output = f"{name} failed: {type(e).__name__}: {e}"
    # 内容里写明发言人：网关转发给模型时可能丢掉 name 字段，监督者会分不清是谁做了什么
    message = HumanMessage(content=f"[{name}] {output}", name=name)
    if log is not None:
        log.append(message)  # 组内出错或超出步数时，已完成的成果仍保存在 log 里
    return {"messages": [message]}


def _create_supervisor(llm, system_prompt: str, members: dict, prelude=None, log: Optional[list] = None):
    """LLM 路由：用结构化输出选择下一个执行者或 FINISH。

    members: {名称: 职责说明}。同一执行者被派活达到 MAX_CALLS_PER_WORKER 次后不再选它；
    路由调用本身失败（如网络故障）时记录错误并结束，而不是让整个流程崩溃。
    """
    names = list(members)
    options = ["FINISH"] + names
    route_schema = {
        "title": "route",
        "description": "Select the next worker to act, or FINISH when the task is done.",
        "type": "object",
        "properties": {"next": {"type": "string", "enum": options}},
        "required": ["next"],
    }
    roster = "\n".join(f"- {n}: {d}" for n, d in members.items())
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="messages"),
        ("system",
         "Given the conversation above (each worker's reply starts with [its name]), who should act next?"
         " Or should we FINISH? Select one of: {options}."
         " Pick a worker only for its own specialty, and never pick a worker whose part is already done."),
    ]).partial(options=str(options), team_members=roster)
    chain = prompt | llm.with_structured_output(route_schema)

    def node(state):
        view = prelude(state) if prelude else state
        try:
            output = chain.invoke(view)
            choice = output.get("next") if isinstance(output, dict) else None
        except Exception as e:
            print(f"  [research_team] supervisor routing failed: {type(e).__name__}: {e}")
            note = HumanMessage(content=f"[supervisor] routing failed: {type(e).__name__}: {e}", name="supervisor")
            if log is not None:
                log.append(note)
            return {"next": "FINISH", "messages": [note]}
        calls = {n: sum(1 for m in state["messages"] if getattr(m, "name", None) == n) for n in names}
        if choice not in options or (choice != "FINISH" and calls[choice] >= MAX_CALLS_PER_WORKER):
            choice = "FINISH"
        return {"next": choice}

    return node


class TeamState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    team_members: str
    next: str
    current_files: str


def _team_graph(llm, supervisor_prompt: str, workers: dict, prelude=None, log: Optional[list] = None):
    """workers: {名称: (职责说明, 工具列表, 系统提示)}；prelude 在组员和组长工作前补充状态（如当前文件列表）。"""
    graph = StateGraph(TeamState)
    for name, (_, tools, prompt) in workers.items():
        agent = _create_worker(llm, tools, prompt)
        if prelude is not None:
            agent = RunnableLambda(prelude) | agent
        graph.add_node(name, functools.partial(_worker_node, agent=agent, name=name, log=log))
        graph.add_edge(name, "supervisor")
    roles = {name: description for name, (description, _, _) in workers.items()}
    graph.add_node("supervisor", _create_supervisor(llm, supervisor_prompt, roles, prelude=prelude, log=log))
    graph.add_conditional_edges("supervisor", lambda s: s["next"], {**{n: n for n in workers}, "FINISH": END})
    graph.set_entry_point("supervisor")
    return graph.compile()


# ---------------------------------------------------------------- 组装两层图并运行
def run(task: str, llm=None) -> str:
    llm = llm or gateway_chat(temperature=0.3)
    workdir = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    workdir.mkdir(parents=True, exist_ok=True)
    create_outline, read_document, write_document, edit_document, plot_chart = _writing_tools(workdir)

    def current_files(state):
        files = sorted(p.name for p in workdir.iterdir() if p.is_file())
        listing = "\n".join(f" - {f}" for f in files) if files else "No files written yet."
        return {**state, "current_files": listing}

    research_log, writing_log = [], []
    research_team = _team_graph(
        llm,
        "You are a supervisor managing a financial research team. Workers:\n{team_members}\n"
        "Given the request, respond with the worker to act next. Each worker will perform a task and respond"
        " with their results and status. Respond with FINISH once the request has been researched well enough"
        " to write a report.",
        {
            "Searcher": ("finds up-to-date information with web search and the latest financial news",
                         [web_search, latest_news],
                         "You are a research assistant who finds up-to-date information using web search and financial news."),
            "WebScraper": ("reads specific web pages (URLs found by teammates) for detailed facts and figures",
                           [scrape_webpage],
                           "You read specific web pages (URLs found by your teammates) to extract detailed facts and figures."),
            "DataAnalyst": ("retrieves structured market and financial data: prices, statements, shareholders, fund flows",
                            [financial_data],
                            "You retrieve structured market and financial data (prices, financial statements, shareholders,"
                            " fund flows) for the companies in the request and summarize the key numbers."),
        },
        log=research_log,
    )
    writing_team = _team_graph(
        llm,
        "You are a supervisor managing a report-writing team. Workers:\n{team_members}\n"
        "Files currently in the working directory:\n{current_files}\n"
        "Given the request and the research findings, respond with the worker to act next. A good order is:"
        " ChartGenerator if there are numeric series worth plotting, then DocWriter to write the report file."
        " Respond with FINISH once a report (.md) file exists.",
        {
            "NoteTaker": ("writes an outline of the report (optional, for long reports)",
                          [create_outline, read_document],
                          "You are a senior researcher who writes the outline of the report.\n"
                          "Files currently in the working directory:\n{current_files}"),
            "DocWriter": ("writes the final Markdown report to a .md file",
                          [write_document, edit_document, read_document],
                          "You are an expert writer producing a well-structured Markdown research report from the"
                          " research findings in the conversation, in the same language as the original request."
                          " You MUST save the report with write_document (e.g. 'report.md'); replying with the text alone"
                          " does not count. Cite sources (URLs) where you use them, and embed existing chart files"
                          " with Markdown image syntax, e.g. ![title](chart.png).\n"
                          "Files currently in the working directory:\n{current_files}"),
            "ChartGenerator": ("draws line/bar charts (PNG) from numeric data in the findings",
                               [plot_chart, read_document],
                               "You are a data-visualization expert. Draw charts from numeric series in the findings"
                               " (e.g. prices over time) with plot_chart, then reply with the chart file names."
                               " Only draw charts; do not write the report text, DocWriter does that.\n"
                               "Files currently in the working directory:\n{current_files}"),
        },
        prelude=current_files,
        log=writing_log,
    )

    def team_node(team, team_name: str, log: list):
        def node(state):
            print(f"[research_team] {team_name} started")
            handoff = _truncate("\n\n".join(m.content for m in state["messages"]), HANDOFF_LIMIT)
            log.clear()
            try:
                team.invoke(
                    {"messages": [HumanMessage(content=handoff)], "team_members": "", "next": "", "current_files": ""},
                    {"recursion_limit": TEAM_RECURSION_LIMIT},
                )
            except Exception as e:
                if os.environ.get("FF_DEBUG"):
                    traceback.print_exc()
                log.append(HumanMessage(content=f"{team_name} stopped early: {type(e).__name__}: {e}"))
            collected = list(log)
            findings = "\n\n".join(m.content for m in collected) or "(no output)"
            return {"messages": [HumanMessage(content=f"[{team_name}]\n{findings}", name=team_name)]}
        return node

    class State(TypedDict):
        messages: Annotated[List[BaseMessage], operator.add]
        next: str

    top = StateGraph(State)
    top.add_node("ResearchTeam", team_node(research_team, "ResearchTeam", research_log))
    top.add_node("WritingTeam", team_node(writing_team, "WritingTeam", writing_log))
    top.add_node("supervisor", _create_supervisor(
        llm,
        "You are the supervisor of a financial research project. Teams:\n{team_members}\n"
        "Files currently in the working directory:\n{current_files}\n"
        "Let ResearchTeam gather information and data first (skip it if the request already provides all the"
        " material), then let WritingTeam write the final report to a file. Respond with FINISH once a report"
        " (.md) file exists.",
        {"ResearchTeam": "searches the web and news, reads pages and pulls market/financial data",
         "WritingTeam": "draws charts and writes the final Markdown report file"},
        prelude=current_files,
    ))
    top.add_edge("ResearchTeam", "supervisor")
    top.add_edge("WritingTeam", "supervisor")
    top.add_conditional_edges("supervisor", lambda s: s["next"],
                              {"ResearchTeam": "ResearchTeam", "WritingTeam": "WritingTeam", "FINISH": END})
    top.set_entry_point("supervisor")
    graph = top.compile()

    messages: List[BaseMessage] = [HumanMessage(content=task)]
    try:
        for step in graph.stream({"messages": [HumanMessage(content=task)], "next": ""},
                                 {"recursion_limit": TOP_RECURSION_LIMIT}):
            for node, update in step.items():
                if node == "supervisor" and update:
                    print(f"[research_team] supervisor -> {update.get('next')}")
                if update and update.get("messages"):
                    messages += update["messages"]
    except Exception as e:
        messages.append(HumanMessage(content=f"Supervisor stopped early: {type(e).__name__}: {e}"))

    # 结果：报告正文（最大的 Markdown 文件）+ 文件列表；没有写出报告时返回各组的发现
    files = sorted(p for p in workdir.iterdir() if p.is_file())
    reports = sorted((p for p in files if p.suffix.lower() == ".md" and "outline" not in p.stem.lower()),
                     key=lambda p: p.stat().st_size, reverse=True)
    file_list = "\n".join(f"- {p}" for p in files) or "(none)"
    if reports:
        body = f"Final report ({reports[0].name}):\n\n" + _truncate(reports[0].read_text(encoding="utf-8"), 8000)
    else:
        body = "No report file was written. Team findings:\n\n" + _truncate("\n\n".join(m.content for m in messages[1:]), 8000)
    return f"Research team finished. Output folder: {workdir}\nFiles:\n{file_list}\n\n{body}"


class Supervisor:
    """兼容旧接口：Supervisor(llm).handle_query(query)。"""

    def __init__(self, llm=None):
        self.llm = llm

    def handle_query(self, query: str) -> str:
        return run(query, llm=self.llm)


if __name__ == "__main__":
    print(run("搜索腾讯最近的新闻并写一份简短的总结报告。"))

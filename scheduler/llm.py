"""统一的对话模型入口。

所有对话模型都通过 config.ini 里配置的 OpenAI 兼容网关（[OPENAI] BASE_URL）调用同一个模型（[OPENAI] GPT4O）。
原来分散在各处的 Claude 3、Groq Llama 3 / Mixtral、Together Llama 3 模型均已下线，统一改用这里。
换模型只需改 config.ini 里的 GPT4O 一项。
"""
from langchain_openai import ChatOpenAI
from config_loader import GPT4O, OPENAI_API_KEY


def gateway_chat(temperature: float = 0.5, **kwargs) -> ChatOpenAI:
    # base_url 来自 config_loader 导出的 OPENAI_BASE_URL 环境变量。
    # 单次请求最多等 120 秒（默认是 600 秒），网络卡住时尽快失败并由客户端自动重试
    kwargs.setdefault("timeout", 120)
    kwargs.setdefault("max_retries", 2)
    return ChatOpenAI(model=GPT4O, api_key=OPENAI_API_KEY, temperature=temperature, **kwargs)  # type: ignore

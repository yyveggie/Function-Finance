import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from phi.assistant.assistant import Assistant
from phi.llm.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools
from config_loader import GPT4O, OPENAI_API_KEY

assistant = Assistant(
    # 原为 Claude 3 Opus（已下线）；OpenAIChat 通过 OPENAI_BASE_URL 走网关上的统一模型
    llm=OpenAIChat(model=GPT4O, api_key=OPENAI_API_KEY),
    tools=[YFinanceTools(
        stock_price=True, 
        analyst_recommendations=True, 
        company_info=True, 
        company_news=True,
        stock_fundamentals=True,
        income_statements=True,
        key_financial_ratios=True,
        technical_indicators=True,
        )],
    show_tool_calls=True,
    markdown=True,
) # type: ignore

def run(query):
    result = assistant.run(query)
    return ''.join(list(result))

if __name__ == '__main__':
    query = "What is the stock price of NVDA"
    response = run(query)
    print(response)
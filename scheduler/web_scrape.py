import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import re
import asyncio
from loguru import logger
from web_search import (
    scrape_content,
    searxng_search
    )  # google_search 未被使用（依赖冷门的 googlesearch 包）；embedding_rag 只在第 3 级检索时按需导入
from textwrap import dedent
from langchain.prompts import PromptTemplate
from config_loader import SEARCH_LEVEL

# 从用户问题中去掉"最新""新闻""有哪些"之类的词，只留下公司名/主题词，用于新闻检索
_NEWS_FILLER = re.compile(
    r"(你好|您好|最新的?|最近的?|今天的?|今日|有关|关于|相关的?|新闻|资讯|消息|动态|报道|有哪些|是什么|哪些|一下|帮我|请|查询?|看看|的"
    r"|\blatest\b|\brecent\b|\bnews\b|\babout\b|\btoday\b|[?？!！,，。.、:：])",
    re.I,
)


def _news_keyword(query: str) -> str:
    keyword = re.sub(r"\s+", " ", _NEWS_FILLER.sub(" ", query)).strip()
    return keyword or query


class QueryProcessor:
    """最新新闻检索。

    原来用 Google Custom Search 和 Bing Search API：前者已不再向新项目开放（403），
    后者已被微软下线（401），现在改为两个免 key 的新闻源：
    - 东方财富个股/关键词新闻（akshare.stock_news_em）：中文财经新闻，适合 A 股、港股
    - DuckDuckGo 新闻（ddgs）：补充海外和综合新闻，只取最近一个月
    """
    def __init__(self):
        self.REFERENCE_NUM = 10
        self.summarize_template = dedent("""
            I am your assistant, dedicated to helping you fulfill user requests.
            
            The structure of the obtained data is usually presented as a list of dictionaries, where each dictionary represents a piece of data with the keys "context" and "url", or "value"(if any).

            Write an accurate and detailed answer for the given question using only the provided data. Incorporating the relevant information into the answer and cite the corresponding data source using the format [x], where x is the index of the data source (key 'url') in the provided list.

            You must only use information from the provided data. Use an unbiased and journalistic tone. 
            
            There may be expired data in the provided context, please pay attention to filtering. Today's date: {today}. 
            
            Combine the data together into a coherent answer. Do not repeat text.

            Cite the data sources in the appropriate parts of the answer using the [x] format.

            After your response, you MUST provide the sources you used in the following format:

            [Your Response]

            Sources:

            [1] Source 1 URL

            [2] Source 2 URL

            ...

            The sources should be listed in the order they appear in your response, with each source URL on a new line, preceded by its corresponding number in square brackets.

            Here is the obtained data:

            {contexts_and_urls}

            """)
        self.prompt = PromptTemplate(input_variables=["today", "contexts_and_urls"], template=self.summarize_template)

    def search_eastmoney_news(self, keyword: str):
        """东方财富新闻（按公司名、股票代码或主题词检索），免 key。"""
        import akshare as ak
        df = ak.stock_news_em(symbol=keyword)
        results = []
        for _, row in df.head(self.REFERENCE_NUM).iterrows():
            results.append({
                "context": f"{row['新闻标题']}：{row['新闻内容']}（{row['发布时间']}，{row['文章来源']}）",
                "url": row["新闻链接"],
            })
        return results

    def search_ddg_news(self, keyword: str):
        """DuckDuckGo 新闻，只取最近一个月，免 key。"""
        from ddgs import DDGS
        region = "cn-zh" if re.search(r"[一-鿿]", keyword) else "wt-wt"
        items = DDGS().news(keyword, region=region, timelimit="m", max_results=self.REFERENCE_NUM) or []
        items = sorted(items, key=lambda x: x.get("date") or "", reverse=True)
        return [
            {"context": f"{x.get('title', '')}：{x.get('body', '')}（{(x.get('date') or '')[:10]}，{x.get('source', '')}）", "url": x.get("url", "")}
            for x in items
        ]

    async def __call__(self, search_keywords: str):
        keyword = _news_keyword(search_keywords)

        async def safe(source_name, fn):
            # 单个新闻源失败（网络、接口变化）不影响另一个
            try:
                return await asyncio.to_thread(fn, keyword)
            except Exception as e:
                logger.warning(f"{source_name} news search failed: {type(e).__name__}: {e}")
                return []

        eastmoney, ddg = await asyncio.gather(
            safe("Eastmoney", self.search_eastmoney_news),
            safe("DuckDuckGo", self.search_ddg_news),
        )
        # 东方财富在前（中文财经），再补充 DuckDuckGo；按链接去重
        contexts_and_urls, seen = [], set()
        for item in eastmoney + ddg:
            if item["url"] and item["url"] not in seen:
                seen.add(item["url"])
                contexts_and_urls.append(item)

        if SEARCH_LEVEL == '3':
            from web_search import embedding_rag  # 可选依赖 embedchain：只有第 3 级检索才需要
            contexts_and_urls = await embedding_rag.run(urls=[item['url'] for item in contexts_and_urls], query=search_keywords)
        elif SEARCH_LEVEL == '2':
            contexts_and_urls = await scrape_content.run(urls=[item['url'] for item in contexts_and_urls])
        elif SEARCH_LEVEL == '1':
            contexts_and_urls = await searxng_search.run(search_keywords=search_keywords)
        
        return dedent(f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
</START>{contexts_and_urls}</END>
After your response, you MUST provide the sources you used in the following format:
[Your Response]
Sources:
[1] Source 1 URL
[2] Source 2 URL
""").strip()
        
async def run(search_keywords: str):
    parser = QueryProcessor()
    return await parser(search_keywords=search_keywords)

if __name__ == "__main__":
    search_keywords = "特斯拉 股价 2024-05-21"  
    print(asyncio.run(run(search_keywords)))
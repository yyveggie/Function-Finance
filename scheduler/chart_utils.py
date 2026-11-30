"""行情截图的公共工具：判断市场、生成截图缓存路径、把英文指标名映射成 msn.cn 图表上的中文名。"""
import re
from datetime import date
from pathlib import Path

CHART_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "charts"

# msn.cn 中文图表页"指标"菜单里的名称
CN_INDICATOR_NAMES = {
    "macd": "移动平均线聚散指标",
    "rsi": "相对强弱指数",
    "bollinger bands": "布林线",
    "stochastic": "随机指标",
    "stochastic oscillator": "随机指标",
}

# A 股 / 港股代码是 4-6 位数字，可带 SH/SZ/HK 前缀或 .SH/.SZ/.SS/.HK 后缀
_CN_TICKER = re.compile(r"^(SH|SZ|HK)?\d{4,6}(\.(SH|SZ|SS|HK))?$")


def infer_area(ticker: str) -> str:
    """数字代码走中文图表（msn.cn），其余按美股处理（stockanalysis.com）。"""
    return "中国" if _CN_TICKER.match(ticker.strip().upper()) else "美国"


def to_cn_indicator(name: str) -> str:
    return CN_INDICATOR_NAMES.get(name.strip().lower(), name)


def chart_path(stock_code: str, selected_indicators, area: str) -> str:
    """截图按 市场 + 代码 + 指标 + 日期 缓存：同一天同一组指标复用，换指标或第二天会重新截图。"""
    CHART_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    market = "cn" if area == "中国" else "us"
    indicators = "-".join(sorted(re.sub(r"\W+", "", i) for i in selected_indicators)) or "none"
    return str(CHART_CACHE_DIR / f"{market}_{stock_code}_{indicators}_{date.today():%Y%m%d}.png")

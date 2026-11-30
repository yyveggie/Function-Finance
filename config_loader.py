import configparser
import os

def load_config():
    config = configparser.ConfigParser()
    config.read('config.ini')
    return config

config = load_config()

OPENAI_API_KEY = config['OPENAI']['API_KEY']
# 可选：OpenAI 兼容网关地址。导出为 OPENAI_BASE_URL 后，未显式传 base_url 的 OpenAI / LangChain 客户端都会走这个网关
OPENAI_BASE_URL = config['OPENAI'].get('BASE_URL', '').strip()
if OPENAI_BASE_URL:
    os.environ.setdefault('OPENAI_BASE_URL', OPENAI_BASE_URL)
GPT35 = config['OPENAI']['GPT35']
GPT4 = config['OPENAI']['GPT4']
GPT4O = config['OPENAI']['GPT4O']

OPENAI_EMBEDDING = config['EMBEDDING']['OPENAI_EMBEDDING']

GROQ_API_KEY = config['GROQ']['API_KEY']
GROQ_LLAMA3_8B = config['GROQ']['LLAMA3_8B']
GROQ_LLAMA3_70B = config['GROQ']['LLAMA3_70B']
GROQ_MIXTRAL_8x7B = config['GROQ']['MIXTRAL_8x7B']
GROQ_GEMMA_7B = config['GROQ']['GEMMA_7B']

TOGETHER_API_KEY = config['TOGETHER']['API_KEY']
TOGETHER_LLAMA3_8B = config['TOGETHER']['LLAMA3_8B']
TOGETHER_LLAMA3_70B = config['TOGETHER']['LLAMA3_70B']
TOGETHER_QWEN15_32B = config['TOGETHER']['QWEN15_32B']
TOGETHER_NOUSHERMESLLAMA2_13B = config['TOGETHER']['NOUSHERMESLLAMA2_13B']

COHERE_API_KEY = config['COHERE']['API_KEY']
COMMAND_R_PLUS = config['COHERE']['COMMAND_R_PLUS']

CLAUDE_HAIKU = config['CLAUDE']['HAIKU']
CLAUDE_OPUS = config['CLAUDE']['OPUS']
CLAUDE_API_KEY = config['CLAUDE']['API_KEY']

FIREWORKS_API_KEY = config['FIREWORKS']["API_KEY"]
FIREWORKS_HERMES2PRO_MISTRAL_7B = config['FIREWORKS']['HERMES2PRO_MISTRAL_7B']

ZEN_API_KEY = config['ZEN']['API_KEY']
BASE_URL = config["ZEN"]['BASE_URL']

SEARCH_LEVEL = config["SETTINGS"]['SEARCH_LEVEL']
SEARCH_WEB_NUM = config["SETTINGS"]['SEARCH_WEB_NUM']

TOPIC = config["SETTINGS"]['TOPIC']

FREEIMAGE_API_KEY = config["UPLOAD"]['FREEIMAGE_API_KEY']

SERPAPI_API_KEY = config["SERPAPI"]["API_KEY"]

# 原来直接写在源码里的密钥（已移到 config.ini）；缺少对应段时为空字符串
FINNHUB_API_KEY = config.get('FINNHUB', 'API_KEY', fallback='')
OPENWEATHER_API_KEY = config.get('OPENWEATHER', 'API_KEY', fallback='')
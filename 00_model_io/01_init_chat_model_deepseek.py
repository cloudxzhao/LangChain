"""
使用 init_chat_model 调用 DeepSeek
DeepSeek API 兼容 OpenAI 协议，走 model_provider="openai"
"""
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv("../.env")

model = init_chat_model(
    "deepseek-v4-pro",
    model_provider="openai",
    temperature=0.7,
    max_tokens=1024,
    openai_api_key=os.environ["DEEPSEEK_API_KEY"],
    openai_api_base=os.environ["DEEPSEEK_BASE_URL"],
)

response = model.invoke("用一句话介绍 DeepSeek V4")
print(response.content)

"""
使用 ChatDeepSeek 直接调用 DeepSeek（langchain_deepseek 官方包），
这里就不用指定 api_key 和 api_base，
因为 DeepSeek 会自动从环境变量中获取。
"""
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(
    model="deepseek-v4-pro",
    temperature=0.7,
    max_tokens=1024,
)

response = model.invoke("用一句话介绍自己")
print(response.content)


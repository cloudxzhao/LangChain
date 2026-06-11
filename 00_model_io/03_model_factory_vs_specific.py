"""
创建 ChatModel 的两种方式对比：
  方式一：init_chat_model() — 通用工厂函数
  方式二：ChatDeepSeek / ChatOpenAI — 特定包下的类
"""
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

load_dotenv("../.env")

# ─── 方式一：init_chat_model 通用工厂 ───
print("=" * 60)
print("方式一：init_chat_model() — 通用工厂函数")
print("=" * 60)

# 自动识别：传入模型名，自动匹配对应的提供商
model1 = init_chat_model("deepseek-chat", temperature=0.7)

# 显式指定：对于协议兼容的模型（如 DeepSeek 兼容 OpenAI），可以指定 model_provider
model2 = init_chat_model(
    "deepseek-chat",
    model_provider="openai",
    temperature=0.7,
    openai_api_key=os.environ["DEEPSEEK_API_KEY"],
    openai_api_base=os.environ["DEEPSEEK_BASE_URL"],
)

r1 = model1.invoke("你是谁？")
print(f"[自动识别] {r1.content}\n")

r2 = model2.invoke("你是谁？")
print(f"[显式指定] {r2.content}\n")


# ─── 方式二：特定包下的类 ───
print("=" * 60)
print("方式二：ChatDeepSeek / ChatOpenAI — 特定类")
print("=" * 60)

# ChatDeepSeek：deepseek 官方包，自动从环境变量读密钥
model3 = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
r3 = model3.invoke("用一句话介绍 DeepSeek")
print(f"[ChatDeepSeek] {r3.content}\n")

# ChatOpenAI：使用 DeepSeek 的 API 地址（因为 DeepSeek 兼容 OpenAI 协议）
model4 = ChatOpenAI(
    model="deepseek-chat",
    temperature=0.7,
    openai_api_key=os.environ["DEEPSEEK_API_KEY"],
    openai_api_base=os.environ["DEEPSEEK_BASE_URL"],
)
r4 = model4.invoke("用一句话介绍 DeepSeek")
print(f"[ChatOpenAI 调 DeepSeek] {r4.content}\n")


# ─── 小结：各自优势 ───
print("=" * 60)
print("对比总结")
print("=" * 60)
print("""
init_chat_model()
  - 优势：切换模型只需改字符串，import 不变
  - 劣势：无法使用提供商特有的参数（如 response_format、thinking）
  - 适用：需要频繁切换模型提供商的场景

ChatDeepSeek / ChatOpenAI 等特定类
  - 优势：支持提供商特有的参数，IDE 类型提示完整
  - 劣势：切换提供商需要改 import
  - 适用：固定使用某个提供商的场景
""")

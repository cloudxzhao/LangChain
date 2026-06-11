"""
OutputParser 核心解析器使用示例
"""
import json
from dotenv import load_dotenv
from langchain_core.output_parsers import (
    StrOutputParser,
    CommaSeparatedListOutputParser,
    MarkdownListOutputParser,
    JsonOutputParser,
    XMLOutputParser,
)
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. StrOutputParser — 最常用，只提取文本 ───
print("=" * 60)
print("1. StrOutputParser — 从 AIMessage 中提取文本")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("human", "用一句话介绍{topic}"),
]) | model | StrOutputParser()

result = chain.invoke({"topic": "Python"})
print(f"类型: {type(result).__name__} → str")
print(f"内容: {result}\n")

# 对比不用 StrOutputParser
raw = (ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")]) | model).invoke({"topic": "Python"})
print(f"无 parser 时: type={type(raw).__name__}, content={raw.content}\n")

# ─── 2. CommaSeparatedListOutputParser — 逗号分隔列表 ───
print("=" * 60)
print("2. CommaSeparatedListOutputParser — 逗号分隔列表")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("system", "列出{topic}的三个主要特征，用逗号分隔"),
    ("human", "开始"),
]) | model | CommaSeparatedListOutputParser()

result = chain.invoke({"topic": "Python语言"})
print(f"类型: {type(result).__name__} → list")
for i, item in enumerate(result, 1):
    print(f"  {i}. {item}")
print()

# ─── 3. JsonOutputParser — 解析 JSON ───
print("=" * 60)
print("3. JsonOutputParser — 解析 JSON 输出")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON 格式，不要 markdown 代码块标记"),
    ("human", "介绍{topic}，包含 name 和 description 字段"),
    ]) | model | JsonOutputParser()

result = chain.invoke({"topic": "LangChain"})
print(f"类型: {type(result).__name__} → dict")
print(f"内容: {json.dumps(result, ensure_ascii=False, indent=2)}\n")

# ─── 4. XMLOutputParser — 解析 XML ───
print("=" * 60)
print("4. XMLOutputParser — 解析 XML 输出")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("system", "你的输出必须是合法的 XML，有且只有一个根元素 <root>"),
    ("human", "介绍{topic}的三个特征，用 <item><name>...</name><desc>...</desc></item> 结构"),
]) | model | XMLOutputParser()

result = chain.invoke({"topic": "Python"})
print(f"类型: {type(result).__name__} → dict")
print(f"内容: {json.dumps(result, ensure_ascii=False, indent=2)}")
print("（注意：XML 解析依赖模型输出格式，实际中比 JSON 更容易失败）\n")

# ─── 5. chain 中直接 .invoke() 和 .parse() 对比 ───
print("=" * 60)
print("解析器本质：先 invoke 模型，再 parse 消息")
print("=" * 60)

parser = StrOutputParser()
ai_msg = model.invoke("说你好")
print(f"step1: model.invoke → {type(ai_msg).__name__}")
text = parser.invoke(ai_msg)  # parse 也可以直接 invoke
print(f"step2: parser.invoke → {type(text).__name__}: {text}")

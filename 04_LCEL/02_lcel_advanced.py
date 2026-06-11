"""
LCEL 进阶：条件分支 / 流式处理 / 错误回退 / 自定义
"""
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
    RunnableWithFallbacks,
)
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 1. RunnableBranch — 条件路由 ───
print("=" * 60)
print("1. RunnableBranch: 条件分支")
print("=" * 60)

# 根据输入选择不同的 prompt
poetry_prompt = ChatPromptTemplate.from_messages([
    ("human", "写一首关于{topic}的诗，20字以内"),
])
history_prompt = ChatPromptTemplate.from_messages([
    ("human", "介绍{topic}的历史，30字以内"),
])
default_prompt = ChatPromptTemplate.from_messages([
    ("human", "用一句话介绍{topic}"),
])

def route(x: dict) -> str:
    return x.get("style", "default")

# 如果 style=poetry 走诗，style=history 走历史，否则走默认
branch = RunnableBranch(
    (lambda x: x.get("style") == "poetry", poetry_prompt | model | StrOutputParser()),
    (lambda x: x.get("style") == "history", history_prompt | model | StrOutputParser()),
    default_prompt | model | StrOutputParser(),
)

chain = {"topic": RunnablePassthrough(), "style": RunnablePassthrough()} | RunnablePassthrough().assign(
    response=branch,
)

result = chain.invoke({"topic": "Python", "style": "poetry"})
print(f"  [诗] {result['response']}\n")

result = chain.invoke({"topic": "Python", "style": "history"})
print(f"  [历史] {result['response']}\n")

result = chain.invoke({"topic": "Python", "style": "other"})
print(f"  [默认] {result['response']}\n")


# ─── 2. stream — 流式输出 ───
print("=" * 60)
print("2. stream: 流式输出（逐 chunk）")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("human", "用一句话介绍{topic}"),
]) | model | StrOutputParser()

print("  流式输出: ", end="", flush=True)
for chunk in chain.stream({"topic": "Python"}):
    print(chunk, end="", flush=True)
print("\n")


# ─── 3. batch — 批量处理 ───
print("=" * 60)
print("3. batch: 批量处理多个输入")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("human", "用5个字介绍{topic}"),
]) | model | StrOutputParser()

results = chain.batch([
    {"topic": "Python"},
    {"topic": "Java"},
    {"topic": "Rust"},
])
for topic, res in zip(["Python", "Java", "Rust"], results):
    print(f"  {topic:8s} → {res}")


# ─── 4. chain 内部结构 ───
print("\n" + "=" * 60)
print("4. 链的内部结构")
print("=" * 60)

chain = (
    ChatPromptTemplate.from_messages([("human", "介绍{topic}")])
    | model
    | StrOutputParser()
)
print(f"  链的步骤数: {len(list(chain.steps))}")
for i, step in enumerate(chain.steps):
    print(f"  步骤{i}: {step.__class__.__name__}")
print()


# ─── 5. 自定义 Runnable — 任意逻辑都能当节点 ───
print("=" * 60)
print("5. 自定义 Runnable 节点")
print("=" * 60)

def format_response(text: str) -> str:
    return f"🤖 AI 回复:\n{text}\n---"

chain = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | model
    | StrOutputParser()
    | RunnableLambda(format_response)
)
print(f"  {chain.invoke({'topic': 'Python'})}\n")


# ─── 6. 组合：并行 + 分配 + 合并 ───
print("=" * 60)
print("6. 组合实战：先写故事 + 诗，再合并")
print("=" * 60)

write_story = ChatPromptTemplate.from_messages([
    ("human", "用30字内写一个关于{topic}的故事"),
]) | model | StrOutputParser()

write_poem = ChatPromptTemplate.from_messages([
    ("human", "用20字内写一首关于{topic}的诗"),
]) | model | StrOutputParser()

chain = (
    RunnableParallel(story=write_story, poem=write_poem)
    | RunnableLambda(lambda x: f"故事: {x['story']}\n诗:   {x['poem']}")
)

result = chain.invoke({"topic": "编程"})
print(f"  {result}")

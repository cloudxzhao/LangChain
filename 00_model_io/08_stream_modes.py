"""
Stream 进阶：astream / astream_events / stream_mode / 自定义 stream

LangChain 1.x 中 stream 有三种层次：
  1. model.stream() — 最底层，逐 token 返回
  2. chain.stream() — chain 级别流式
  3. chain.astream_events() — 最详细，可监听每个节点的开始/结束/token
"""
import asyncio
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── helper ───
def divider(title):
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print(f"{'=' * 60}")


# ════════════════════════════════════════════════════════
# Part A: 同步 stream — 基础
# ════════════════════════════════════════════════════════
divider("Part A: 同步 stream")

chain = (
    ChatPromptTemplate.from_messages([("human", "用 20 个字介绍{topic}")])
    | model
    | StrOutputParser()
)

print("  逐 token 输出: ", end="", flush=True)
for chunk in chain.stream({"topic": "深度学习"}):
    print(chunk, end="", flush=True)
print()


# ════════════════════════════════════════════════════════
# Part B: 异步 astream — 与同步 stream 用法几乎一样
# ════════════════════════════════════════════════════════
async def demo_astream():
    divider("Part B: astream — 异步流式")
    print("  逐 token 输出: ", end="", flush=True)
    async for chunk in chain.astream({"topic": "机器学习"}):
        print(chunk, end="", flush=True)
    print()


# ════════════════════════════════════════════════════════
# Part C: astream_events — 详细事件流（生产级必须掌握）
# ════════════════════════════════════════════════════════
async def demo_astream_events():
    divider("Part C: astream_events — 详细事件流")

    chain2 = (
        ChatPromptTemplate.from_messages([
            ("system", "你是一个简洁的助手，每次回答不超过10个字"),
            ("human", "{input}"),
        ])
        | model
        | StrOutputParser()
    )

    print("  事件流（监听每个节点的开始/结束/token）:")
    print("-" * 40)
    async for event in chain2.astream_events(
        {"input": "解释什么是梯度下降"},
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")

        # on_chat_model_stream: 模型产出的每个 token
        if kind == "on_chat_model_stream":
            chunk_content = event["data"]["chunk"].content
            if chunk_content:
                print(chunk_content, end="", flush=True)

        # on_chat_model_start / on_chat_model_end: 模型调用开始/结束
        elif kind in ("on_chat_model_start", "on_chat_model_end"):
            marker = "▶" if kind == "on_chat_model_start" else "■"
            print(f"  [{marker}] {name} {kind}", flush=True)

    print()


# ════════════════════════════════════════════════════════
# Part D: astream_events 实战 — 追踪 LCEL 链的每个步骤
# ════════════════════════════════════════════════════════
async def demo_astream_events_trace():
    divider("Part D: astream_events 链追踪 — 看清每一步")

    def add_exclamation(text: str) -> str:
        """在结果末尾加感叹号"""
        return text + "!!!"

    # 多步骤链
    chain3 = (
        ChatPromptTemplate.from_messages([("human", "用5个字介绍{topic}")])
        | model
        | StrOutputParser()
        | RunnableLambda(add_exclamation)
    )

    print("  链步骤: ChatPromptTemplate → ChatDeepSeek → StrOutputParser → Lambda(add!)")
    print("-" * 40)

    async for event in chain3.astream_events(
        {"topic": "Python"},
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"].content
            if chunk:
                print(chunk, end="", flush=True)

        elif kind == "on_chain_start":
            print(f"\n  [链开始] {name}")

        elif kind == "on_chain_end":
            output = event["data"].get("output", "")
            if isinstance(output, str):
                print(f"  [链结束] {name} → {output!r}")

    print()


# ════════════════════════════════════════════════════════
# Part E: 自定义 stream 行为 — Generator 型 Runnable
# ════════════════════════════════════════════════════════
async def demo_custom_stream():
    divider("Part E: 自定义 stream 行为")

    def token_counter(text: str):
        """模拟：把 sentence 拆成一个一个词流出"""
        for word in text.split():
            yield word + " "

    # 用 transform 包装 generator，实现自定义流式
    from langchain_core.runnables import RunnableGenerator

    counter = RunnableGenerator(token_counter)

    chain4 = (
        ChatPromptTemplate.from_messages([("human", "用10个字介绍{topic}")])
        | model
        | StrOutputParser()
        | counter
    )

    print("  按词切分流式: ", end="", flush=True)
    async for chunk in chain4.astream({"topic": "Python"}):
        print(chunk, end="", flush=True)
    print()


# ════════════════════════════════════════════════════════
# 运行所有异步演示
# ════════════════════════════════════════════════════════
if __name__ == "__main__":
    asyncio.run(demo_astream())
    asyncio.run(demo_astream_events())
    asyncio.run(demo_astream_events_trace())
    asyncio.run(demo_custom_stream())

    divider("总结")
    print("""
  流式调用三层次：
    ┌────────────────────┬─────────────────────────────────┐
    │ model.stream()      │ 底层：返回 AIMessageChunk         │
    │ chain.stream()      │ 中层：最终输出逐 token            │
    │ chain.astream_events│ 高层：监听每一步、每个节点事件     │
    └────────────────────┴─────────────────────────────────┘

  实际项目建议：
    - 只需展示文本流 → chain.stream() / chain.astream()
    - 需要 UI 动画/进度提示/调试 → chain.astream_events()
    - 第 6 模块 Agent 中还会用到 stream_mode 更高级的用法
""")

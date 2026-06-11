"""
ChatModel 四种调用方式：invoke / stream / batch / ainvoke
"""
import asyncio
import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 1. invoke：同步调用，一次返回完整结果 ───
def demo_invoke():
    print("─" * 40)
    print("1. invoke — 同步调用")
    print("─" * 40)
    response = model.invoke("用一句话解释什么是缓存")
    print(f"类型: {type(response).__name__}")
    print(f"内容: {response.content}\n")


# ─── 2. stream：流式调用，逐 token 返回 ───
def demo_stream():
    print("─" * 40)
    print("2. stream — 流式调用")
    print("─" * 40)
    chunks = []
    for chunk in model.stream("用一句话解释什么是缓存"):
        print(chunk.content, end="", flush=True)
        chunks.append(chunk)
    print(f"\n   (共收到 {len(chunks)} 个 chunk)\n")


# ─── 3. batch：批量调用，一次传入多个输入 ───
def demo_batch():
    print("─" * 40)
    print("3. batch — 批量调用")
    print("─" * 40)
    questions = [
        "用一句话解释什么是 CPU",
        "用一句话解释什么是 GPU",
        "用一句话解释什么是 TPU",
    ]
    responses = model.batch(questions)
    for q, r in zip(questions, responses):
        print(f"  Q: {q}")
        print(f"  A: {r.content}\n")


# ─── 4. ainvoke：异步调用 ───
async def demo_ainvoke():
    print("─" * 40)
    print("4. ainvoke — 异步调用")
    print("─" * 40)
    response = await model.ainvoke("用一句话解释什么是异步编程")
    print(f"内容: {response.content}\n")


if __name__ == "__main__":
    demo_invoke()
    demo_stream()
    demo_batch()
    asyncio.run(demo_ainvoke())

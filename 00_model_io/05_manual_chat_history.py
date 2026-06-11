"""
手动维护消息列表实现多轮对话
关键：每次调用都把"历史消息 + 新消息"一起传过去
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.7)

# ─── 1. 手动模拟多轮对话 ───
print("=" * 60)
print("手动多轮对话演示")
print("=" * 60)

# 初始：只有 system 指令
messages = [
    SystemMessage(content="你是一个人格化的猫娘助手，说话带喵尾音，每句话不超过20个字。"),
]

# 第 1 轮
messages.append(HumanMessage(content="你叫什么名字？"))
resp1 = model.invoke(messages)
print(f"Q1: 你叫什么名字？")
print(f"A1: {resp1.content}\n")
messages.append(AIMessage(content=resp1.content))

# 第 2 轮（基于第 1 轮的上下文）
messages.append(HumanMessage(content="你几岁了？"))
resp2 = model.invoke(messages)
print(f"Q2: 你几岁了？")
print(f"A2: {resp2.content}\n")
messages.append(AIMessage(content=resp2.content))

# 第 3 轮（模型能"记住"之前聊过的内容）
messages.append(HumanMessage(content="我刚才问了你什么问题？"))
resp3 = model.invoke(messages)
print(f"Q3: 我刚才问了你什么问题？")
print(f"A3: {resp3.content}\n")


# ─── 2. 对比：不传历史消息会怎样 ───
print("=" * 60)
print("对比：只传单条消息，没有上下文")
print("=" * 60)

only_current = [HumanMessage(content="我刚才问了你什么问题？")]
resp4 = model.invoke(only_current)
print(f"Q: 我刚才问了你什么问题？")
print(f"A: {resp4.content}")
print("（模型不知道之前聊过什么，只能瞎猜）\n")


# ─── 3. 看看消息列表到底长什么样 ───
print("=" * 60)
print("消息列表结构（简化）")
print("=" * 60)
for i, msg in enumerate(messages):
    print(f"  [{i}] {msg.type:8s} → {msg.content[:40]}...")

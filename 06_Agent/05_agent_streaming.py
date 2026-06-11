"""
Agent 流式输出：astream_events + stream_mode

生产环境中 Agent 流式输出的三种方式：
  1. graph.stream() — 基础流式，按状态更新输出
  2. graph.astream_events() — 详细事件，每个 node/tool/token 都有通知
  3. stream_mode — 控制输出粒度：updates / values / messages / debug
"""
import sys
import asyncio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 公共组件 ───
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def get_weather(city: str) -> str:
    """查询城市天气"""
    weather_data = {"北京": "晴 25°C", "上海": "多云 28°C", "深圳": "阵雨 30°C"}
    return weather_data.get(city, f"未找到{city}的天气")


@tool
def add(a: int, b: int) -> int:
    """两数相加"""
    return a + b


tools = [get_weather, add]
tool_node = ToolNode(tools)


def call_model(state: AgentState) -> dict:
    response = model.bind_tools(tools).invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
graph = builder.compile()


# ════════════════════════════════════════════════════════
# 1. graph.stream() — 基础流式，按 node 更新
# ════════════════════════════════════════════════════════
print("=" * 60)
print("1. graph.stream() — 每个节点完成后输出一次更新")
print("=" * 60)

print("  [同步 stream]")
for chunk in graph.stream(
    {"messages": [HumanMessage(content="北京天气怎么样？")]},
    stream_mode="updates",
):
    for node_name, update in chunk.items():
        if node_name == "agent":
            msg = update.get("messages", [None])[0]
            if msg and hasattr(msg, "content") and msg.content:
                print(f"    [{node_name}] {msg.content[:120]}")
            if msg and hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"    [{node_name}] → 调用工具: {tc['name']}({tc['args']})")
        elif node_name == "tools":
            for msg in update.get("messages", []):
                print(f"    [{node_name}] {msg.content[:80]}")
print()


# ════════════════════════════════════════════════════════
# 2. stream_mode="messages" — token 级别流式
# ════════════════════════════════════════════════════════
print("=" * 60)
print("2. stream_mode='messages' — token 级流式")
print("=" * 60)

# messages 模式：LLM 每输出一个 token 就推送
print("  [token 级流式] ", end="", flush=True)
for msg_chunk, metadata in graph.stream(
    {"messages": [HumanMessage(content="用一句话介绍 Python")]},
    stream_mode="messages",
):
    # msg_chunk 是 AIMessageChunk，metadata 包含节点信息
    if msg_chunk.content and isinstance(msg_chunk.content, str):
        print(msg_chunk.content, end="", flush=True)
print("\n")


# ════════════════════════════════════════════════════════
# 3. stream_mode="debug" — 详细调试信息
# ════════════════════════════════════════════════════════
print("=" * 60)
print("3. stream_mode='debug' — 最新详细调试（LangGraph 1.x）")
print("=" * 60)

print("  [debug 信息]")
for info in graph.stream(
    {"messages": [HumanMessage(content="1+1等于几？")]},
    stream_mode="debug",
):
    # debug 模式输出每一步的内部信息
    kind = info.get("type", "")
    step = info.get("step", "")
    if kind == "task_result":
        print(f"    完成: {info.get('name', step)}")
    elif kind == "task":
        print(f"    开始: {info.get('name', step)}, 输入: {str(info.get('input', ''))[:50]}")
print()


# ════════════════════════════════════════════════════════
# 4. astream_events — 异步事件流（生产级）
# ════════════════════════════════════════════════════════
async def demo_astream_events():
    print("=" * 60)
    print("4. astream_events — 异步全事件流")
    print("=" * 60)

    print("  [异步全事件流]")
    async for event in graph.astream_events(
        {"messages": [HumanMessage(content="深圳天气怎么样？然后计算 100+200")]},
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                print(chunk.content, end="", flush=True)

        elif kind == "on_tool_start":
            print(f"\n  🔧 [调用工具] {event['name']}", flush=True)

        elif kind == "on_tool_end":
            output = event["data"].get("output", "")
            print(f"  ✅ [工具完成] {event['name']} → {str(output)[:60]}", flush=True)
    print()


# 运行异步演示
asyncio.run(demo_astream_events())


# ════════════════════════════════════════════════════════
# 5. stream_mode 组合
# ════════════════════════════════════════════════════════
print("=" * 60)
print("5. stream_mode 组合 — 同时获取 updates + messages")
print("=" * 60)

print("  [组合模式]")
for chunk in graph.stream(
    {"messages": [HumanMessage(content="1+2=?")]},
    stream_mode=["updates", "messages"],
):
    for msg, meta in chunk[1] if isinstance(chunk, tuple) and len(chunk) > 1 else []:
        # Skip, just showing the concept
        pass
    if isinstance(chunk, tuple):
        updates, messages_stream = chunk
        for node, update in updates.items():
            if node == "agent":
                msgs = update.get("messages", [])
                for m in msgs:
                    if hasattr(m, "content") and m.content:
                        print(f"  [agent] {m.content[:80]}")
print()


# ════════════════════════════════════════════════════════
# 6. 总结
# ════════════════════════════════════════════════════════
print("=" * 60)
print("6. Agent 流式模式对比")
print("=" * 60)
print("""
  ┌────────────────────┬─────────────────────────────────────────────┐
  │ 模式                 │ 用途                                        │
  ├────────────────────┼─────────────────────────────────────────────┤
  │ stream_mode=updates │ 每节点完成后推送状态更新（最常用）              │
  │ stream_mode=messages│ 每个 LLM token 都推送，适合打字机效果           │
  │ stream_mode=debug   │ 每个任务的输入/输出，调试 agent 决策流程         │
  │ stream_mode=values  │ 每次状态变化后推送完整状态                      │
  │ astream_events()    │ 所有事件统一流，可区分 tool/chain/model 事件     │
  └────────────────────┴─────────────────────────────────────────────┘

  建议：
    - UI 打字机效果 → stream_mode="messages"
    - 显示工具调用步骤 → stream_mode="updates"
    - 调试死循环/决策问题 → stream_mode="debug"
    - 生产级全功能 → astream_events() + 事件分发
""")

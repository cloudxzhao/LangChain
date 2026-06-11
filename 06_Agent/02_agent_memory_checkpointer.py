"""
LangGraph Agent 进阶：用 MemorySaver 实现多轮对话记忆
"""
import sys
import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. 定义状态（与 01 相同）───
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ─── 2. 定义工具（与 01 相同）───
@tool
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """获取当前时间，format 为时间格式字符串"""
    return datetime.datetime.now().strftime(format)


@tool
def add(a: int, b: int) -> int:
    """将两个数相加"""
    return a + b


tools = [get_current_time, add]
tool_node = ToolNode(tools)


# ─── 3. 定义节点（与 01 相同）───
def call_model(state: AgentState) -> dict:
    model_with_tools = model.bind_tools(tools)
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ─── 4. 构建图 ───
builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {
    "tools": "tools",
    END: END,
})
builder.add_edge("tools", "agent")

# 关键：编译时传入 MemorySaver
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# ─── 5. 测试 ───
config_1 = {"configurable": {"thread_id": "thread-1"}}

# --- 会话1：多轮对话 ---
print("=" * 60)
print("线程 thread-1: 第一轮")
print("=" * 60)
result = graph.invoke(
    {"messages": [HumanMessage(content="你好，我叫小明。帮我查一下现在几点了。")]},
    config_1,
)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:200]}")

print()
print("=" * 60)
print("线程 thread-1: 第二轮（应该记住我叫小明）")
print("=" * 60)
result = graph.invoke(
    {"messages": [HumanMessage(content="我叫什么名字？我刚才问了什么？")]},
    config_1,
)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:200]}")

# --- 会话2：新线程，无记忆 ---
print()
print("=" * 60)
print("线程 thread-2: 新会话（不应该知道小明）")
print("=" * 60)
config_2 = {"configurable": {"thread_id": "thread-2"}}
result = graph.invoke(
    {"messages": [HumanMessage(content="我叫什么名字？")]},
    config_2,
)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:200]}")

# --- 演示：同一线程可以继续 ---
print()
print("=" * 60)
print("线程 thread-1: 第三轮（继续记住）")
print("=" * 60)
result = graph.invoke(
    {"messages": [HumanMessage(content="我刚才第一轮问了什么？")]},
    config_1,
)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:200]}")

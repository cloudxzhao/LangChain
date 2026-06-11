"""
LangGraph Agent 入门：用 StateGraph + ToolNode 构建最简 ReAct 循环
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

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. 定义状态 ───
class AgentState(TypedDict):
    """Agent 的状态，核心就是 messages 列表"""
    messages: Annotated[list, add_messages]


# ─── 2. 定义工具 ───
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


# ─── 3. 定义节点 ───
def call_model(state: AgentState) -> dict:
    """调用模型，模型根据绑定的工具自动决定是否 tool_call"""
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

graph = builder.compile()


# ─── 5. 测试 ───
print("=" * 60)
print("测试1: 工具调用 — 查询时间")
print("=" * 60)
result = graph.invoke({"messages": [HumanMessage(content="现在几点了？")]})
for m in result["messages"]:
    role = "用户" if m.type == "human" else "AI" if m.type == "ai" else f"工具:{m.name}"
    print(f"[{role}] {m.content[:100]}")

print()
print("=" * 60)
print("测试2: 工具调用 — 计算")
print("=" * 60)
result = graph.invoke({"messages": [HumanMessage(content="123 + 456 等于多少？")]})
for m in result["messages"]:
    if m.type == "tool":
        print(f"[工具:{m.name}] {m.content}")
    elif m.type == "ai" and m.content:
        print(f"[AI] {m.content[:100]}")

print()
print("=" * 60)
print("测试3: 无需工具 — 直接回答")
print("=" * 60)
result = graph.invoke({"messages": [HumanMessage(content="你好，请介绍一下你自己")]})
for m in result["messages"]:
    if m.type == "ai":
        print(f"[AI] {m.content[:150]}")

"""
LangGraph Agent 进阶：create_agent 工厂函数 vs StateGraph 手动构建

对比两种方式：
  Part A — create_agent()：官方推荐，一行代码创建 ReAct Agent
  Part B — StateGraph 手动：完全自控，实现复杂模式（反思 Agent）
"""
import sys
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)
reflect_model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 公共工具定义 ───
@tool
def add(a: int, b: int) -> int:
    """将两个数相加"""
    return a + b


@tool
def search_web(query: str) -> str:
    """搜索网络信息"""
    database = {
        "python": "Python 是一种解释型高级编程语言，由 Guido van Rossum 于 1991 年发布。",
        "langchain": "LangChain 是一个用于构建 LLM 应用的开源框架，支持工具调用和 Agent。"
                     "LangChain 1.x 版本以 LangGraph 为核心，推荐使用图来构建 Agent。",
        "langgraph": "LangGraph 是一个构建可控 Agent 的状态图引擎，核心概念是 State、Nodes、Edges。"
                     "与传统 AgentExecutor 不同，LangGraph 使用显式状态图来控制 Agent 的决策流程。",
    }
    for key, value in database.items():
        if key in query.lower():
            return value
    return f"未找到关于 '{query}' 的信息"


tools = [add, search_web]


# ====================================================================
# Part A: create_agent — 官方推荐方式，简洁高效
# ====================================================================
print("=" * 60)
print("Part A: create_agent() — 一行创建 ReAct Agent")
print("=" * 60)

from langchain.agents import create_agent

agent_a = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是一个有用的助手，可以使用工具来搜索信息和计算。",
)

print("代码量对比:")
print("  create_agent: 5 行参数 → 一个完整可用的 React Agent")
print("  StateGraph:   30+ 行 (定义状态 + 节点 + 条件边 + 编译)")
print()

result_a = agent_a.invoke(
    {"messages": [HumanMessage(content="搜索 LangChain 是什么，然后计算 456 + 789")]},
)
for m in result_a["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:200]}")
    elif m.type == "tool":
        print(f"[工具:{m.name}] {m.content[:80]}")
print()


# ====================================================================
# Part B: StateGraph 手动 — 全控制，实现 create_agent 做不了的事
# ====================================================================
print("=" * 60)
print("Part B: StateGraph 手动 — 反思 Agent（create_agent 无法实现）")
print("=" * 60)
print("create_agent 只用 ReAct 循环，没法加反思审查、自定义状态等逻辑")
print("以下用 StateGraph 实现一个带自我审查的反思 Agent:\n")

# ─── B1. 自定义状态 ───
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int


# ─── B2. 节点 ───
def generate(state: AgentState) -> dict:
    """主生成节点"""
    response = model.bind_tools(tools).invoke(state["messages"])
    return {"messages": [response]}


tools_map = {t.name: t for t in tools}


def execute_tools(state: AgentState) -> dict:
    """手动执行工具"""
    last = state["messages"][-1]
    if not hasattr(last, "tool_calls") or not last.tool_calls:
        return {"messages": []}

    result = []
    for tc in last.tool_calls:
        fn = tools_map[tc["name"]]
        try:
            r = fn.invoke(tc["args"])
        except Exception as e:
            r = f"错误: {e}"
        result.append(ToolMessage(content=str(r), tool_call_id=tc["id"], name=tc["name"]))
    return {"messages": result}


REFLECT_PROMPT = """你是严格的答案审查员。审查以下回答：
标准：1)准确完整 2)工具结果正确使用 3)简洁无冗余
合格回复 "PASS"，需改进回复 "IMPROVE: <建议>"。"""


def reflect(state: AgentState) -> dict:
    """反思节点"""
    review = reflect_model.invoke([
        SystemMessage(content=REFLECT_PROMPT),
        HumanMessage(content=f"审查：{[m.content for m in state['messages']]}"),
    ])
    return {
        "messages": [AIMessage(content=f"[反思] {review.content}")],
        "iteration": state["iteration"] + 1,
    }


# ─── B3. 条件路由 ───
def route_gen(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "reflect"


def route_reflect(state: AgentState) -> str:
    last = state["messages"][-1]
    text = last.content if last.content else ""
    if state["iteration"] >= 3:
        print(f"  [反思] 达到最大迭代({state['iteration']})，强制结束")
        return END
    if "PASS" in text and "IMPROVE" not in text:
        print(f"  [反思] 审查通过 ✅")
        return END
    print(f"  [反思] 需改进，第{state['iteration'] + 1}轮重新生成 ↩")
    return "generate"


# ─── B4. 构建图 ───
builder = StateGraph(AgentState)
builder.add_node("generate", generate)
builder.add_node("tools", execute_tools)
builder.add_node("reflect", reflect)
builder.add_edge(START, "generate")
builder.add_conditional_edges("generate", route_gen, {"tools": "tools", "reflect": "reflect"})
builder.add_edge("tools", "generate")
builder.add_conditional_edges("reflect", route_reflect, {"generate": "generate", END: END})
graph_b = builder.compile()

result_b = graph_b.invoke({
    "messages": [HumanMessage(content="搜索 LangChain 是什么，然后计算 456 + 789")],
    "iteration": 0,
})
for m in result_b["messages"]:
    if m.type == "ai" and not str(m.content).startswith("[反思]"):
        print(f"[AI] {m.content[:200]}")
    elif m.type == "tool":
        print(f"[工具:{m.name}] {m.content[:80]}")
print(f"迭代次数: {result_b['iteration']}")


# ====================================================================
# 对比总结
# ====================================================================
print()
print("=" * 60)
print("对比总结")
print("=" * 60)
print("""
┌──────────────┬─────────────────────────┬──────────────────────────┐
│              │  create_agent()         │  StateGraph 手动          │
├──────────────┼─────────────────────────┼──────────────────────────┤
│ 代码量        │  5~10 行                │  30~80 行                │
│ ReAct 循环    │  内置，自动              │  需手动写节点+条件边       │
│ 自定义状态    │  有限（固定 messages）    │  任意扩展                 │
│ 复杂模式      │  依赖 middleware         │  完全自由                 │
│ 反思/审查     │  难以实现               │  原生支持                 │
│ checkpointer  │  参数传入                │  参数传入                 │
│ interrupt     │  参数传入                │  参数传入 + interrupt()   │
│ 适用场景      │  标准工具调用 Agent       │  复杂 Agent 架构          │
│ 推荐度        │  ⭐⭐⭐ 入门首选         │  ⭐⭐⭐ 进阶必须          │
└──────────────┴─────────────────────────┴──────────────────────────┘

建议：先用 create_agent 快速验证想法，需要复杂控制时切换到 StateGraph。
两者底层都是同一个 StateGraph 引擎，共享 checkpointer/interrupt 等基础设施。
""")

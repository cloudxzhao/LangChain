"""
LangGraph Agent 进阶：人工批准/拒绝工具调用 — 两种方式对比

Part A — StateGraph 手动 + interrupt()：细粒度，按工具类型决定是否暂停
Part B — create_agent + interrupt_before：极简，所有工具执行前统一暂停
"""
import sys
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. 定义状态 ───
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ─── 2. 定义工具 ───
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气"""
    weather_data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "阵雨，30°C"}
    return weather_data.get(city, f"没有 {city} 的天气数据")


@tool
def delete_file(filepath: str) -> str:
    """删除指定文件（危险操作，需要人工确认）"""
    return f"[模拟] 文件 {filepath} 已被删除"


tools = [get_weather, delete_file]
tools_map = {t.name: t for t in tools}


# ─── 3. 自定义工具节点：内置人工批准 ───
def tools_with_approval(state: AgentState) -> dict:
    """自定义工具执行节点，对危险工具调用 interrupt() 请求人工批准"""
    last_message = state["messages"][-1]
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return {"messages": []}

    tool_messages = []
    for tc in last_message.tool_calls:
        fn = tools_map[tc["name"]]

        # 危险工具：中断请求人工批准
        if tc["name"] == "delete_file":
            approved = interrupt({
                "question": f"是否允许执行 {tc['name']}({tc['args']})?",
                "tool_call": tc,
                "danger": True,
            })
            if approved != "yes":
                tool_messages.append(
                    ToolMessage(
                        content=f"用户拒绝了此操作: {tc['name']}({tc['args']})",
                        tool_call_id=tc["id"],
                    )
                )
                continue

        # 安全工具或已批准：直接执行
        try:
            result = fn.invoke(tc["args"])
        except Exception as e:
            result = f"执行失败: {e}"
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return {"messages": tool_messages}


# ─── 4. Agent 节点 ───
def call_model(state: AgentState) -> dict:
    model_with_tools = model.bind_tools(tools)
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ─── 5. 构建图 ───
def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", tools_with_approval)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {
    "tools": "tools",
    END: END,
})
builder.add_edge("tools", "agent")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

print("图结构: START → agent → tools(含 interrupt) / END")
print("         tools → agent → ...")
print()


# ====================================================================
# Part A: StateGraph 手动 + interrupt() — 细粒度控制
# ====================================================================
print("=" * 60)
print("Part A: StateGraph 手动 + interrupt() — 按工具类型细粒度暂停")
print("=" * 60)
print("代码量: ~80行 | 特点: delete_file 暂停，get_weather 不暂停")
print()

# ─── A1. 演示1：安全工具 — 直接执行不中断 ───
print("=" * 60)
print("演示1: 查询天气（安全工具，不触发中断）")
print("=" * 60)
config1 = {"configurable": {"thread_id": "safe-demo"}}
result = graph.invoke(
    {"messages": [HumanMessage(content="查询北京的天气")]},
    config1,
)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:150]}")
    elif m.type == "tool":
        print(f"[工具:{m.name}] {m.content}")


# ─── A2. 演示2：危险工具 — 触发 interrupt，模拟拒绝 ───
print()
print("=" * 60)
print("演示2: 删除文件 — interrupt() 暂停，人工拒绝")
print("=" * 60)
config2 = {"configurable": {"thread_id": "danger-demo"}}

# 第1步：invoke 触发中断
result = graph.invoke(
    {"messages": [HumanMessage(content="删除 /tmp/test.txt 文件")]},
    config2,
)
# print final AI response
for m in result["messages"]:
    if m.type == "ai" and m.content:
        content = m.content[:200]
        print(f"[AI] {content}")

# 第2步：检查中断状态
snapshot = graph.get_state(config2)
print(f"\n当前暂停位置: {snapshot.next}")
pending = snapshot.values["messages"][-1]
if hasattr(pending, "tool_calls") and pending.tool_calls:
    for tc in pending.tool_calls:
        print(f"待批准: {tc['name']}({tc['args']})")

# 第3步：拒绝 — 用 Command(resume="no") 拒绝执行
print('[人工] 拒绝此操作 → Command(resume="no")')
result2 = graph.invoke(Command(resume="no"), config2)
for m in result2["messages"]:
    if m.type == "tool" and "拒绝" in str(m.content):
        print(f"[工具:被拒] {m.content}")
    elif m.type == "ai" and m.content:
        print(f"[AI 最终] {m.content[:200]}")


# ─── A3. 演示3：危险工具 — 触发 interrupt，模拟批准 ───
print()
print("=" * 60)
print("演示3: 删除文件 — interrupt() 暂停，人工批准")
print("=" * 60)
config3 = {"configurable": {"thread_id": "approve-demo"}}

result = graph.invoke(
    {"messages": [HumanMessage(content="删除 /tmp/test.txt 文件")]},
    config3,
)
snapshot3 = graph.get_state(config3)
pending3 = snapshot3.values["messages"][-1]
if hasattr(pending3, "tool_calls") and pending3.tool_calls:
    for tc in pending3.tool_calls:
        print(f"待批准: {tc['name']}({tc['args']})")
    print('[人工] 批准此操作 → Command(resume="yes")')
    result3 = graph.invoke(Command(resume="yes"), config3)
    for m in result3["messages"]:
        if m.type == "tool" and "删除" not in str(m.content):
            continue
        if m.type == "tool":
            print(f"[工具结果] {m.content}")
        elif m.type == "ai" and m.content:
            print(f"[AI 最终] {m.content[:200]}")


# ====================================================================
# Part B: create_agent + interrupt_before — 极简方式，相同效果
# ====================================================================
print()
print("=" * 60)
print("Part B: create_agent + interrupt_before — 极简实现")
print("=" * 60)
print("代码量: ~10行 | 特点: 参数即功能，所有工具统一暂停")
print()

from langchain.agents import create_agent

agent_b = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是一个助手。使用工具前会暂停等待批准。",
    checkpointer=memory,
    interrupt_before=["tools"],
)

# ── B1. 安全工具也会暂停（和 Part A 的区别）──
print("─" * 40)
print("B1: 查询天气 — 所有工具都暂停（与 Part A 的区别）")
print("─" * 40)
config_b1 = {"configurable": {"thread_id": "create-agent-1"}}
for event in agent_b.stream(
    {"messages": [HumanMessage(content="查询北京的天气")]},
    config_b1,
):
    for node in event:
        print(f"  [{node}]")

snap = agent_b.get_state(config_b1)
last = snap.values["messages"][-1]
for tc in (last.tool_calls if hasattr(last, "tool_calls") else []):
    print(f"  待批准: {tc['name']}({tc['args']})")
print("  [人工] 批准 → agent.invoke(None, config)")
result = agent_b.invoke(None, config_b1)
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"  [AI] {m.content[:150]}")
    elif m.type == "tool":
        print(f"  [工具] {m.content}")

# ── B2. 危险工具 — 暂停后拒绝 ──
print()
print("─" * 40)
print("B2: 删除文件 — 暂停后拒绝执行")
print("─" * 40)
config_b2 = {"configurable": {"thread_id": "create-agent-2"}}
for event in agent_b.stream(
    {"messages": [HumanMessage(content="删除 /tmp/test.txt 文件")]},
    config_b2,
):
    for node in event:
        print(f"  [{node}]")

snap2 = agent_b.get_state(config_b2)
last2 = snap2.values["messages"][-1]
for tc in (last2.tool_calls if hasattr(last2, "tool_calls") else []):
    print(f"  待批准: {tc['name']}({tc['args']})")
    print("  [人工] 拒绝 → 不调用 invoke()，工具不会执行")

# 验证：确实没执行
snap3 = agent_b.get_state(config_b2)
print(f"  确认: 暂停在 {snap3.next}，工具未执行")


# ====================================================================
# 对比总结
# ====================================================================
print()
print("=" * 60)
print("对比总结: 两种 Human-in-the-Loop 方式")
print("=" * 60)
print("""
┌──────────────────┬────────────────────────────┬───────────────────────────┐
│                  │ Part A: StateGraph+interrupt()│ Part B: create_agent()    │
├──────────────────┼────────────────────────────┼───────────────────────────┤
│ 代码量            │ ~80 行                      │ ~10 行                    │
│ 暂停粒度          │ 细粒度：按工具类型决定       │ 粗粒度：所有工具统一暂停    │
│ 暂停逻辑          │ interrupt() 函数            │ interrupt_before 参数      │
│ 恢复方式          │ Command(resume="yes"/"no")  │ invoke(None, config)      │
│ 拒绝机制          │ 注入 ToolMessage 拒绝消息    │ 不调用 invoke()           │
│ 节点可见性        │ 自定义节点代码，完全可控     │ 节点被封装，不可见          │
│ 适用场景          │ 需要精细区分工具类型         │ 快速原型，简单需求          │
│ 底层              │ 同一个 CompiledStateGraph   │ 同一个 CompiledStateGraph  │
└──────────────────┴────────────────────────────┴───────────────────────────┘

建议：
  - 快速原型 → create_agent + interrupt_before
  - 需要区分"安全工具自动执行、危险工具需批准" → StateGraph + interrupt()
  - 两者可混用：create_agent 做基础框架，middleware 注入自定义逻辑
""")

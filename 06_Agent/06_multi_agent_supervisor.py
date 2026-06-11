"""
多 Agent 协作：Supervisor 模式

这是 LangGraph 多 Agent 模式中最经典的一种：
  - Supervisor Agent：负责理解用户意图、分派任务给子 Agent、汇总结果
  - Specialist Agents：各自拥有不同的工具和能力
  - 子 Agent 之间不直接通信，都通过 Supervisor 协调

本示例：
  Supervisor ←→ [CoderAgent, ResearcherAgent]
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition, create_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ════════════════════════════════════════════════════════
# 1. 定义 Specialist Agent 各自的工具
# ════════════════════════════════════════════════════════

# ── Researcher 工具 ──
@tool
def search_knowledge(topic: str) -> str:
    """搜索编程知识"""
    database = {
        "python": "Python 是解释型语言，1991年由 Guido van Rossum 创建。支持 OOP/FP/过程式。",
        "golang": "Go 是 Google 2009年发布的编译型语言，goroutine 用于并发，静态类型。",
        "rust": "Rust 是 Mozilla 的系统编程语言，所有权系统保证内存安全，2015年 1.0。",
        "http": "HTTP 是无状态应用层协议，常见方法 GET/POST/PUT/DELETE，状态码 2xx/4xx/5xx。",
        "sql": "SQL 是结构化查询语言，用于关系数据库。核心操作 SELECT/INSERT/UPDATE/DELETE。",
    }
    for key, value in database.items():
        if key in topic.lower():
            return value
    return f"关于'{topic}'的知识: [模拟搜索结果] 这是一个重要的编程概念。"


@tool
def search_best_practices(topic: str) -> str:
    """搜索{topic}相关的编程最佳实践"""
    practices = {
        "python": "Python 最佳实践: 遵循 PEP8，用类型注解 + mypy，虚拟环境隔离，pytest 测试。",
        "golang": "Go 最佳实践: 小接口，显式错误处理，defer 清理，goroutine + channel 并发。",
        "rust": "Rust 最佳实践: 善用 Result/Option，遵循 Clippy，控制 unsafe 范围。",
    }
    for key, value in practices.items():
        if key in topic.lower():
            return value
    return f"{topic}的最佳实践: 遵循语言规范，编写可测试代码，使用版本控制。"


# ── Coder 工具 ──
@tool
def write_code(language: str, task: str) -> str:
    """用指定编程语言生成代码片段"""
    examples = {
        "python": {
            "sort": "sorted_list = sorted(items, key=lambda x: x['score'], reverse=True)",
            "read file": "with open('file.txt', 'r') as f:\n    content = f.read()",
            "api": "import requests\nresponse = requests.get(url, headers={'Authorization': f'Bearer {token}'})",
        },
        "golang": {
            "sort": "sort.Slice(items, func(i, j int) bool { return items[i].Score > items[j].Score })",
            "read file": "data, err := os.ReadFile('file.txt')",
        },
    }
    lang_examples = examples.get(language.lower(), {})
    for key_match, code in lang_examples.items():
        if key_match in task.lower():
            return code
    return f"// {language} - {task}:\n// TODO: 根据具体需求调整\n// 建议使用 {language} 标准库实现"


@tool
def review_code(language: str, code: str) -> str:
    """审查代码质量"""
    return f"[Code Review] {language} 代码审查完成: 语法正确, 建议添加错误处理, 考虑边界条件。"


# ════════════════════════════════════════════════════════
# 2. 创建 Specialist Agents
# ════════════════════════════════════════════════════════

researcher_agent = create_agent(
    model=model,
    tools=[search_knowledge, search_best_practices],
    system_prompt="""你是技术研究助手。你可以:
1. search_knowledge — 搜索编程概念和技术知识
2. search_best_practices — 搜索最佳实践

当你收集到足够的信息后，直接回复用户。以"研究结论:"开头，给出清晰完整的答案。""",
)

coder_agent = create_agent(
    model=model,
    tools=[write_code, review_code],
    system_prompt="""你是编程助手。你可以:
1. write_code — 生成代码片段
2. review_code — 审查代码

当你完成任务后，直接回复用户。以"代码结果:"开头，给出代码和简要说明。""",
)


# ════════════════════════════════════════════════════════
# 3. 定义 Supervisor 状态
# ════════════════════════════════════════════════════════
class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next_agent: str


# 子 Agent 名称到 agent 对象的映射
AGENTS = {
    "researcher": researcher_agent,
    "coder": coder_agent,
}


def call_specialist(state: SupervisorState) -> dict:
    """Supervisor 调用指定的子 Agent"""
    agent_name = state["next_agent"]
    agent = AGENTS[agent_name]

    # 调用子 Agent，只传 messages
    result = agent.invoke({"messages": state["messages"]})

    # 提取最后一次 AI 回复
    last_msg = result["messages"][-1]
    return {"messages": [last_msg]}


def supervisor(state: SupervisorState) -> dict:
    """Supervisor 决策：判断该调用哪个子 Agent 还是结束"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是任务调度主管。根据用户需求和对话历史，决定下一步行动。

可用专家:
  - researcher: 技术研究，搜索知识/最佳实践
  - coder: 编写和审查代码
  - FINISH: 任务已完成，可以结束

回复规则（严格）:
  - 用户有研究需求 → researcher
  - 用户有代码需求 → coder
  - 如果 researcher 和 coder 都已完成 → FINISH
  - 如果只有一个专家就够 → 只调用它，完成后 FINISH

只回复一个词: researcher / coder / FINISH"""),
        ("human", "对话历史:\n{history}\n\n当前需求: {input}"),
    ])

    # 构造输入
    user_msg = state["messages"][0].content if state["messages"] else ""
    history_text = ""
    for m in state["messages"]:
        role = "用户" if m.type == "human" else "AI" if m.type == "ai" else m.type
        content = m.content[:100] if m.content else ""
        history_text += f"[{role}] {content}\n"

    response = model.invoke(prompt.invoke({"history": history_text, "input": user_msg}))
    decision = response.content.strip().lower()

    print(f"  [Supervisor 决策] → {decision}")

    if "coder" in decision:
        return {"next_agent": "coder"}
    elif "researcher" in decision:
        return {"next_agent": "researcher"}
    else:
        return {"next_agent": "FINISH"}


def route_supervisor(state: SupervisorState) -> str:
    """根据 Supervisor 决策路由"""
    if state["next_agent"] == "FINISH" or state["next_agent"] not in AGENTS:
        return END
    return state["next_agent"]


# ════════════════════════════════════════════════════════
# 4. 构建 Supervisor 图
# ════════════════════════════════════════════════════════
builder = StateGraph(SupervisorState)

builder.add_node("supervisor", supervisor)
builder.add_node("researcher", call_specialist)
builder.add_node("coder", call_specialist)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route_supervisor, {
    "researcher": "researcher",
    "coder": "coder",
    END: END,
})
builder.add_edge("researcher", "supervisor")  # 执行完回 Supervisor
builder.add_edge("coder", "supervisor")

graph = builder.compile()


# ════════════════════════════════════════════════════════
# 5. 测试
# ════════════════════════════════════════════════════════

print("=" * 60)
print("测试1: 纯研究问题 → 只需 Researcher")
print("=" * 60)
result = graph.invoke({
    "messages": [HumanMessage(content="帮我查一下 Rust 语言的并发模型和最佳实践")],
    "next_agent": "",
})
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:300]}")
        print()

print("=" * 60)
print("测试2: 纯代码问题 → 只需 Coder")
print("=" * 60)
result = graph.invoke({
    "messages": [HumanMessage(content="用 Python 写一个读取文件并排序的代码")],
    "next_agent": "",
})
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:300]}")
        print()

print("=" * 60)
print("测试3: 复合问题 → Researcher + Coder 协作")
print("=" * 60)
result = graph.invoke({
    "messages": [HumanMessage(content="先查一下 Go 语言的最佳实践，然后写一个 Go 的排序代码")],
    "next_agent": "",
})
for m in result["messages"]:
    if m.type == "ai" and m.content:
        print(f"[AI] {m.content[:300]}")
        print()


# ════════════════════════════════════════════════════════
# 6. 对比：Supervisor vs 单 Agent
# ════════════════════════════════════════════════════════
print("=" * 60)
print("对比总结")
print("=" * 60)
print("""
  ┌─────────────────────┬──────────────────────────┬──────────────────────────┐
  │                     │ 单 Agent（create_agent）  │ Supervisor 多 Agent        │
  ├─────────────────────┼──────────────────────────┼──────────────────────────┤
  │ 状态图               │ 隐式（内置 ReAct）         │ 显式（自定义 Supervisor+子图） │
  │ 任务分解             │ Agent 自己决定             │ Supervisor 显式分派        │
  │ 子 Agent 隔离         │ 无需                      │ 工具/提示/状态独立          │
  │ 灵活性               │ 低（标准 ReAct）           │ 高（任意图结构）            │
  │ 适用场景             │ 单个领域的工具调用          │ 跨领域协作、职责分离         │
  │ 复杂度               │ 简单                      │ 较高                      │
  └─────────────────────┴──────────────────────────┴──────────────────────────┘

  建议：
    - 工具 ≤ 5 个，单一领域 → create_agent（单 Agent）
    - 工具多，跨领域，需责任分离 → Supervisor 多 Agent
    - 进一步可演化出：Hierarchical Agent / Swarm / Custom Multi-Agent
""")

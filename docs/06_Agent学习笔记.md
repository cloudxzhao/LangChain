# 06_Agent — LangGraph Agent 开发

> **阶段定位**：整个学习的主线！用 LangGraph 构建可控的、有状态的、支持人类干预的智能体。
> **对应代码**：`06_Agent/` 目录下 6 个示例文件。

---

## 一、知识地图

```
01_agent_react_basic.py          → StateGraph + ToolNode 最简 ReAct Agent
02_agent_memory_checkpointer.py  → MemorySaver + thread_id 多轮对话记忆
03_agent_human_in_loop.py        → interrupt() + Command(resume) 人工批准
04_agent_custom_graph.py         → create_agent() 工厂 vs StateGraph 手动（反思Agent）
05_agent_streaming.py            → stream_mode + astream_events 生产级流式
06_multi_agent_supervisor.py     → Supervisor 多 Agent 协作
```

---

## 二、核心知识点

### 2.1 LangGraph 三要素

```
State   → TypedDict，所有节点共享的数据结构
Nodes   → Python 函数，接收 State 返回 State 更新
Edges   → 普通边（固定流向）/ 条件边（动态路由）
```

最简 Agent 图结构：
```
START → agent → [条件判断]
                    ├── 有 tool_calls → tools → agent（循环）
                    └── 无 tool_calls → END（结束）
```

### 2.2 最简 ReAct Agent 实现

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# 1. 定义状态
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 2. 定义节点
def call_model(state: AgentState) -> dict:
    response = model.bind_tools(tools).invoke(state["messages"])
    return {"messages": [response]}

# 3. 构建图
builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {
    "tools": "tools", END: END,
})
builder.add_edge("tools", "agent")

graph = builder.compile()
```

**`tools_condition`**：LangGraph 内置，检查最后一条消息是否有 `tool_calls`，自动决定路由。

### 2.3 Memory — 多轮对话

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# 每次对话用不同 thread_id 区分会话
config = {"configurable": {"thread_id": "user-123"}}

# 第1轮
graph.invoke({"messages": [HumanMessage("我是小明")]}, config)
# 第2轮 — 模型记得小明
graph.invoke({"messages": [HumanMessage("我叫什么？")]}, config)

# 新线程 — 不记得
config2 = {"configurable": {"thread_id": "user-456"}}
graph.invoke({"messages": [HumanMessage("我叫什么？")]}, config2)
# → "我不知道"
```

**关键理解**：`thread_id` 是会话隔离的唯一标识。

### 2.4 Human-in-the-Loop — 人工干预

#### 方式一：StateGraph + interrupt()（细粒度）

```python
from langgraph.types import interrupt, Command

def tools_with_approval(state: AgentState) -> dict:
    for tc in last_message.tool_calls:
        # 危险工具暂停等待批准
        if tc["name"] == "delete_file":
            approved = interrupt({
                "question": "是否允许执行？",
                "tool_call": tc,
            })
            if approved != "yes":
                # 拒绝 → 注入拒绝消息
                tool_messages.append(ToolMessage(
                    content=f"用户拒绝了此操作",
                    tool_call_id=tc["id"],
                ))
                continue
        # 安全工具直接执行
        result = fn.invoke(tc["args"])
        tool_messages.append(ToolMessage(str(result), tool_call_id=tc["id"]))

# 触发中断后，用 Command 恢复
graph.invoke(Command(resume="yes"), config)   # 批准
graph.invoke(Command(resume="no"), config)    # 拒绝
```

#### 方式二：create_agent + interrupt_before（粗粒度）

```python
from langchain.agents import create_agent

agent = create_agent(
    model=model, tools=tools,
    interrupt_before=["tools"],  # 所有工具调用前暂停
)

# 暂停后，invoke(None, config) 继续
result = agent.invoke(None, config)
```

### 2.5 create_agent() vs StateGraph 手动

| | create_agent() | StateGraph 手动 |
|---|---|---|
| 代码量 | 5~10 行 | 30~80 行 |
| ReAct 循环 | 内置 | 需手动写 |
| 自定义状态 | 固定 messages | 任意扩展 |
| 复杂模式（反思等） | 难以实现 | 完全自由 |
| 适用 | 标准工具调用 | 复杂 Agent 架构 |

**推荐策略**：先用 `create_agent` 快速验证，需要复杂控制时切 `StateGraph`。

### 2.6 自定义 Graph — 反思 Agent 示例

在基础 ReAct 之上增加反思节点：

```
START → generate → [条件]
                      ├── tools → generate
                      └── reflect → [条件]
                                       ├── PASS → END
                                       └── IMPROVE → generate
```

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int           # ← 自定义字段，追踪反思次数

def reflect(state: AgentState) -> dict:
    """让另一个模型审查生成结果"""
    review = reflect_model.invoke([
        SystemMessage("审查以下回答是否准确完整..."),
        HumanMessage(str(state["messages"])),
    ])
    return {
        "messages": [AIMessage(f"[反思] {review.content}")],
        "iteration": state["iteration"] + 1,
    }
```

### 2.7 Agent 流式输出

```python
# 模式1: updates — 每节点完成后推送
for chunk in graph.stream(input, stream_mode="updates"):
    for node_name, update in chunk.items():
        print(f"[{node_name}] {update}")

# 模式2: messages — token 级流式（打字机效果）
for msg, metadata in graph.stream(input, stream_mode="messages"):
    print(msg.content, end="")

# 模式3: debug — 完整调试信息
for info in graph.stream(input, stream_mode="debug"):
    print(f"{info['type']}: {info.get('name')}")

# 模式4: astream_events — 生产级全事件流
async for event in graph.astream_events(input, version="v2"):
    if event["event"] == "on_chat_model_stream":
        print(event["data"]["chunk"].content, end="")
    elif event["event"] == "on_tool_start":
        print(f"\n🔧 调用工具: {event['name']}")
```

### 2.8 多 Agent 协作 — Supervisor 模式

```
User → Supervisor ──→ Researcher Agent（搜索+整理）
            │    │
            │    └──→ Coder Agent（写代码+审查）
            │              │
            └──── 汇总 ────┘ → 最终回答
```

```python
# 每个子 Agent 是独立的 create_agent
researcher = create_agent(model, tools=[search_knowledge, ...],
    system_prompt="你是研究员...")

coder = create_agent(model, tools=[write_code, review_code],
    system_prompt="你是程序员...")

# Supervisor 图调度子 Agent
def supervisor(state):
    """LLM 判断当前该让哪个子 Agent 工作"""
    decision = model.invoke(prompt).content
    return {"next_agent": decision}  # "researcher" / "coder" / "FINISH"
```

---

## 三、Agent 模式全景图

```
复杂度 ↑
  │  多 Agent 协作（Supervisor / Swarm）
  │  自定义 Graph（反思 / Plan-Execute / 多步骤）
  │  Human-in-the-Loop（中断批准）
  │  Memory（多轮对话记忆）
  │  ReAct（工具调用循环）
  │  create_agent（一行创建）
  └────────────────────────────────→ 灵活性 →
```

---

## 四、关键设计决策

1. **ReAct 够用就别加复杂度**：大多场景 ReAct + memory + streaming 就够。
2. **MemorySaver 是内存级**：开发环境用，生产切 SqliteSaver 或 PostgresSaver。
3. **工具粒度**：安全工具自动执行，危险工具走 interrupt()。
4. **多 Agent 何时用**：工具 > 10 个且分属于不同领域，或需要责任分离时。

---

## 五、核心 API 速查

```python
# 图构建
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition, create_agent

# 记忆
from langgraph.checkpoint.memory import MemorySaver

# 人工干预
from langgraph.types import interrupt, Command

# 工厂函数
from langchain.agents import create_agent

# 构建
builder = StateGraph(MyState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {"tools":"tools", END:END})
builder.add_edge("tools", "agent")

# 编译（带记忆）
graph = builder.compile(checkpointer=MemorySaver())

# 运行
graph.invoke({"messages": [HumanMessage("...")]}, config={"configurable":{"thread_id":"1"}})

# 流式
graph.stream(input, stream_mode="updates")
graph.stream(input, stream_mode="messages")

# 工厂
agent = create_agent(model, tools, system_prompt="...", checkpointer=memory, interrupt_before=["tools"])
```

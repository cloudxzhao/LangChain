    # LangGraph Agent 参考

> LangGraph 1.1.x | 覆盖 Agent 核心概念到进阶模式

## 一、什么是 LangGraph Agent

Agent 是一个使用 LLM 决定行动步骤的智能体。在 LangGraph 中，Agent 被构建为**状态图（StateGraph）**：LLM 作为"大脑"决定下一步动作 → 执行工具 → 观察结果 → 再次决定 → ... → 最终回答。

```
        用户输入
            │
            ▼
    ┌───────────────┐
    │   agent 节点    │  ← 模型 + 工具
    └───────┬───────┘
            │
    ┌───────▼───────┐
    │  tools_condition│
    │  有 tool_calls?│
    └───┬───────┬───┘
        │       │
        ▼       ▼
    tools     END
        │
        └──→ 回到 agent 节点
```

## 二、核心概念对比

| 概念 | LangChain LCEL | LangGraph |
|------|---------------|-----------|
| 执行模型 | 线性链（数据流） | 状态图（循环+分支） |
| 状态管理 | 隐式透传 | 显式 State TypedDict |
| 循环 | 不支持 | 条件边实现循环 |
| 记忆 | 需手动维护消息列表 | Checkpointer 自动保存 |
| 分支 | RunnableBranch | add_conditional_edges |
| 暂停/恢复 | 不支持 | interrupt_before / interrupt() |

## 三、StateGraph 三要素

### State（状态）

Agent 的核心数据结构，通常是一个 TypedDict：

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史
    # 可扩展自定义字段
    iteration: int       # 迭代计数器
    plan: list[str]      # 计划步骤
```

`add_messages` 是一个 reducer，自动将新消息追加到消息列表，并对相同 ID 的消息做去重替换。

### Nodes（节点）

任何 Python 函数，接收 State，返回 State 的部分更新：

```python
def call_model(state: AgentState) -> dict:
    model_with_tools = model.bind_tools(tools)
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}  # 只返回新增的消息
```

### Edges（边）

控制节点之间的执行流：

```python
# 普通边：无条件跳转
graph.add_edge("node_a", "node_b")

# 条件边：根据状态决定跳转目标
def route(state: AgentState) -> str:
    return "tools" if has_tool_calls(state) else END

graph.add_conditional_edges("agent", route, {
    "tools": "tools",
    END: END,
})
```

## 四、创建方式对比：create_agent vs StateGraph

LangGraph 提供两种创建 Agent 的方式：

| 维度 | `create_agent()` | `StateGraph` 手动 |
|------|-----------------|-------------------|
| 所属包 | `langchain.agents` | `langgraph.graph` |
| 代码量 | 5~10 行 | 30~80 行 |
| 学习曲线 | 低，参数即功能 | 中~高，需理解图概念 |
| ReAct 循环 | 内置，自动 | 需手动写节点 + 条件边 |
| 系统提示 | `system_prompt` 参数 | 手动构建消息列表 |
| 工具执行 | 自动 ToolNode | 手动或 ToolNode |
| 自定义状态 | 有限（固定 messages） | 任意扩展字段 |
| 复杂模式 | 依赖 middleware | 完全自由 |
| checkpointer | 参数传入 | `builder.compile(checkpointer=)` |
| interrupt_before | 参数传入 | `builder.compile(interrupt_before=)` |
| interrupt() | 细粒度，需自定义节点 | 原生支持 |
| middleware | 支持 | 不支持（需自行实现） |
| 底层 | 自动生成 StateGraph | 直接操作 StateGraph |
| 适用场景 | 标准工具调用 Agent | 复杂自定义 Agent 架构 |
| 推荐度 | ⭐⭐⭐ 入门首选 | ⭐⭐⭐ 进阶必须 |

### create_agent 示例

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

agent = create_agent(
    model=ChatDeepSeek(model="deepseek-chat", temperature=0),
    tools=[get_weather, delete_file],
    system_prompt="你是一个有用的助手。",
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],  # 工具执行前暂停
)

# 流式执行，工具调用前自动暂停
for event in agent.stream(
    {"messages": [HumanMessage(content="查北京天气")]},
    {"configurable": {"thread_id": "session-1"}},
):
    for node_name in event:
        print(f"[{node_name}]")

# 检查暂停的工具调用
snapshot = agent.get_state(config)
for tc in snapshot.values["messages"][-1].tool_calls:
    print(f"待批准: {tc['name']}({tc['args']})")

# 批准或拒绝
agent.invoke(None, config)        # 继续执行（批准）
# 不调用 invoke() = 拒绝执行
```

### StateGraph 手动示例（相同功能）

```python
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition, {
    "tools": "tools", END: END,
})
builder.add_edge("tools", "agent")
agent = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],
)
# 使用方式相同：agent.stream() / agent.invoke()
```

> **核心结论**：`create_agent` 和 `StateGraph` 底层是同一套引擎，`create_agent` 的每个参数都映射到 StateGraph 的对应操作。两者返回的都是 `CompiledStateGraph`，使用方式完全一致。

## 五、三种 Agent 架构对比

| 架构 | 适用场景 | 优点 | 缺点 | 文件 |
|------|---------|------|------|------|
| **ReAct（基础循环）** | 简单工具调用 | 实现简单，1-3个工具效果最好 | 无计划性，复杂任务易迷失 | `01_agent_react_basic.py` |
| **ReAct + Checkpointer** | 多轮对话 | 有记忆能力 | 仅限内存，重启丢失 | `02_agent_memory_checkpointer.py` |
| **ReAct + Human-in-the-Loop** | 高风险操作 | 关键操作可暂停审批 | 增加延迟，需要交互设计 | `03_agent_human_in_loop.py` |
| **Reflection（自我修正）** | 需要高质量输出 | 输出质量高，自动修正 | 多倍模型调用，成本高 | `04_agent_custom_graph.py` |

## 六、组件详解

### 5.1 ToolNode — 自动执行工具（⭐推荐）

```python
from langgraph.prebuilt import ToolNode

tools = [add, multiply, get_weather]
tool_node = ToolNode(tools)
# 自动识别 AI 消息中的 tool_calls，执行并包装为 ToolMessage
```

### 5.2 tools_condition — 条件路由（⭐推荐）

```python
from langgraph.prebuilt import tools_condition

# 等价于：
def tools_condition(state):
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END
```

### 5.3 MemorySaver — 多轮记忆

```python
from langgraph.checkpoint.memory import MemorySaver

graph = builder.compile(checkpointer=MemorySaver())

# 通过 thread_id 隔离会话
config = {"configurable": {"thread_id": "session-1"}}
graph.invoke(input_data, config)
```

| Checkpointer | 特点 | 适用场景 |
|-------------|------|---------|
| MemorySaver | 内存存储，进程重启丢失 | 开发调试 |
| SqliteSaver | 本地持久化 | 单机部署 |
| LangGraph Cloud | 云端托管的持久化 | 生产环境 |

### 5.4 interrupt — 人工介入

两种粒度：

```python
# 方式一：interrupt_before — 大粒度，整个节点前暂停
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],
)

# 方式二：interrupt() — 细粒度，节点内部按条件暂停
def tools_with_approval(state):
    for tc in tool_calls:
        if tc["name"] == "delete_file":
            approved = interrupt({"tool": tc})
            if not approved:
                continue  # 跳过危险工具
        result = fn.invoke(tc["args"])
```

| 方式 | 优点 | 缺点 |
|------|------|------|
| interrupt_before | 简单，不改节点代码 | 所有工具都暂停，粒度粗 |
| interrupt() | 精细控制，可传递数据 | 需要自定义节点 |

### 5.5 Command — 恢复执行

```python
from langgraph.types import Command

# interrupt_before 恢复：直接继续
graph.invoke(None, config)

# interrupt() 恢复：传递 resume 值
graph.invoke(Command(resume="yes"), config)   # 批准
graph.invoke(Command(resume="no"), config)    # 拒绝
```

### 5.6 手动工具执行

当不使用 `ToolNode` 时，需要手动处理工具调用：

```python
tools_map = {t.name: t for t in tools}

def execute_tools(state):
    last = state["messages"][-1]
    tool_messages = []
    for tc in last.tool_calls:
        fn = tools_map[tc["name"]]
        result = fn.invoke(tc["args"])
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tc["id"])
        )
    return {"messages": tool_messages}
```

## 七、模型绑定工具

```python
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(model="deepseek-chat", temperature=0)

# bind_tools：让模型知道有哪些工具可用
model_with_tools = model.bind_tools(tools)

# 模型会自动生成 tool_calls（JSON 格式）
response = model_with_tools.invoke(messages)
print(response.tool_calls)  # [{"name": "add", "args": {"a": 1, "b": 2}, "id": "..."}]
```

## 八、预置 vs 手动对比

| 功能 | 预置组件 | 手动实现 | 建议 |
|------|---------|---------|------|
| 工具执行 | `ToolNode(tools)` | 遍历 tool_calls 手动调用 | 入门用预置，理解原理用手动 |
| 条件路由 | `tools_condition` | 自定义 route 函数 | 简单场景用预置 |
| 消息管理 | `add_messages` | 手动 list.append | 始终用 add_messages |

## 九、常见问题

| 问题 | 原因 | 对策 |
|------|------|------|
| 模型不调用工具 | prompt 不够明确 / 模型未绑定工具 | 检查 `bind_tools()`；在 system prompt 中明确工具用途 |
| Agent 死循环 | 模型反复调用同一工具 | 设 `recursion_limit`；在条件边加最大轮数 |
| 多轮对话不记忆 | 没加 checkpointer / thread_id 不一致 | 编译时传 `MemorySaver()`；同一会话用相同 thread_id |
| 工具找不到 | 工具名与模型返回不匹配 | 检查 `@tool` 装饰器的 `name` 属性 |
| interrupt 后不能恢复 | 没配合 checkpointer 使用 | interrupt 必须配合 MemorySaver |
| Unicode 编码错误 (Windows) | 控制台默认 GBK | `sys.stdout.reconfigure(encoding="utf-8")` |

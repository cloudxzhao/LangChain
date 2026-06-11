# 00_model_io — 模型 I/O 基础

> **阶段定位**：LangChain 入门的第一个模块，掌握如何创建模型、调用模型、处理消息。
> **对应代码**：`00_model_io/` 目录下 8 个示例文件（00~08）。

---

## 一、知识地图

```
00_langchain_start            → 环境验证，最基本调用
01_init_chat_model_deepseek   → 两种创建模型的方式（工厂函数 vs 特定类）

02_invoke_stream_batch_ainvoke → 四种调用模式
03_model_factory_vs_specific  → 方式一 vs 方式二 深度对比
04_message_types              → LangChain 消息类型体系
05_manual_chat_history        → 手动管理多轮对话
06_invoke_input_types         → invoke() 能接受的所有输入格式
07_with_structured_output     → 【1.x 推荐】让模型输出结构化数据
08_stream_modes               → 流式输出进阶（astream / astream_events）
```

---

## 二、核心知识点

### 2.1 创建模型：两种方式

| | `init_chat_model()` | `ChatDeepSeek()` |
|---|---|---|
| 类型 | 统一工厂函数 | 提供商特定类 |
| 切换模型 | 改字符串即可 | 需要改 import |
| 特有参数 | 不支持 | 支持（如 `thinking`） |
| 适用 | 频繁切换提供商 | 固定使用某提供商 |

```python
# 方式一：工厂函数
from langchain.chat_models import init_chat_model
model = init_chat_model("deepseek-chat", temperature=0.7)

# 方式二：特定类（自动从环境变量读密钥）
from langchain_deepseek import ChatDeepSeek
model = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
```

**关键理解**：DeepSeek API 兼容 OpenAI 协议，所以可以用 `model_provider="openai"` + DeepSeek 的 key/base 来调。

### 2.2 四种调用模式

| 模式 | 方法 | 返回 | 适用场景 |
|------|------|------|----------|
| 同步 | `invoke()` | `AIMessage` | 普通请求 |
| 流式 | `stream()` | `Iterator[AIMessageChunk]` | 打字机效果 |
| 批量 | `batch()` | `list[AIMessage]` | 多个独立问题 |
| 异步 | `ainvoke()` | `AIMessage` | 异步框架 |

```python
# invoke：一次返回完整结果
response = model.invoke("用一句话介绍 Python")

# stream：逐 token 返回
for chunk in model.stream("用一句话介绍 Python"):
    print(chunk.content, end="")

# batch：批量调用
responses = model.batch(["介绍CPU", "介绍GPU", "介绍TPU"])

# ainvoke：异步
response = await model.ainvoke("介绍异步编程")
```

### 2.3 消息类型体系

LangChain 用消息列表来承载对话上下文。核心四种类型：

```
HumanMessage   → type="human"   用户说的话
AIMessage      → type="ai"      模型回复（可能包含 tool_calls）
SystemMessage  → type="system"  系统指令（设定角色/规则）
ToolMessage    → type="tool"    工具执行结果（必须有 tool_call_id）
```

```python
messages = [
    SystemMessage(content="你是简洁的助手"),
    HumanMessage(content="你是谁？"),
    AIMessage(content="我是AI助手。"),
    HumanMessage(content="1+1等于几？"),
]
response = model.invoke(messages)  # 模型能看到全部历史
```

**AIMessage 附加属性**：`id`、`usage_metadata`（token 消耗）、`tool_calls`（工具调用请求）。

### 2.4 invoke() 输入格式汇总

`invoke()` 接受的类型：`LanguageModelInput = str | PromptValue | Sequence[MessageLikeRepresentation]`

| 格式 | 示例 | 说明 |
|------|------|------|
| `str` | `"介绍Python"` | 最简单 |
| `[BaseMessage]` | `[HumanMessage("...")]` | 最常用 |
| `[tuple]` | `[("system","..."), ("human","...")]` | 元组快捷写��� |
| `[dict]` | `[{"role":"system","content":"..."}]` | 字典格式（兼容 OpenAI） |
| `PromptValue` | `prompt.invoke({...})` | 模板渲染后的值 |
| `[str]` | `["你好", "介绍Python"]` | 多条消息字符串 |

tuple 和 dict 中可以用 `"human"/"user"`、`"ai"/"assistant"` 两种角色名。

### 2.5 手动多轮对话

模型本身**没有记忆**，每次调用都是无状态的。多轮对话靠手动维护消息列表实现：

```python
messages = [SystemMessage(content="你是猫娘助手。")]

# 第1轮
messages.append(HumanMessage(content="你叫什么？"))
resp = model.invoke(messages)
messages.append(AIMessage(content=resp.content))

# 第2轮 — 模型能看到第1轮的上下文
messages.append(HumanMessage(content="我刚才问了什么？"))
resp = model.invoke(messages)
# → 模型"记得"第一轮的问题
```

### 2.6 with_structured_output() — 1.x 核心推荐

这是 LangChain 1.x 中最重要的结构化输出方式，利用模型的 **native function calling** 能力：

```python
from pydantic import BaseModel, Field

class Joke(BaseModel):
    setup: str = Field(description="笑话的铺垫")
    punchline: str = Field(description="笑点")
    rating: int = Field(description="搞笑程度 1-10", ge=1, le=10)

# 一行获得结构化输出
structured_model = model.with_structured_output(Joke)
result = structured_model.invoke("讲一个程序员笑话")
# → result 是 Joke 实例，字段已校验
```

支持：嵌套 Pydantic、`list[Model]`、`Literal` 枚举、`Optional` 字段、系统提示。

**vs PydanticOutputParser**：前者 Schema 由 API 层传给模型（更可靠），后者把 Schema 写在 prompt 里（依赖模型遵守）。

### 2.7 Stream 进阶三层

```
model.stream()       → 最底层，逐 token
chain.stream()       → 中层，最终输出流
chain.astream_events() → 高层，每个节点的开始/结束/token
```

`astream_events(version="v2")` 是生产环境的核心工具，可以：
- 监听 `on_chat_model_stream` → UI 打字机效果
- 监听 `on_chain_start/end` → 进度指示器
- 监听 `on_tool_start/end` → 工具调用状态展示

---

## 三、关键设计决策

1. **选工厂还是特定类**：快速原型/需要切换模型 → 工厂函数；生产环境固定提供商 → 特定类。
2. **多轮对话**：LangChain 1.x 推荐用 LangGraph 的 MemorySaver（见 06_Agent），手动维护只适合简单场景。
3. **结构化输出**：1.x 优先用 `with_structured_output()`，旧代码兼容用 `PydanticOutputParser`。

---

## 四、与后续模块的关系

```
00_model_io（本模块）
    ↓ 提供模型调用 + 消息类型基础
01_PromptTemplate    → 用模板替换硬编码的字符串
02_OutputParser      → 用解析器替代手动提取 content
03_tools             → 用 bind_tools + ToolMessage 让模型调用工具
04_LCEL              → 用 | 把 model 和 prompt/parser 串成链
05_Retrieval         → 用 model 做 RAG 生成
06_Agent             → 用 LangGraph 让 model 自主决策调用工具
```

---

## 五、核心 API 速查

```python
# 创建模型
from langchain.chat_models import init_chat_model
from langchain_deepseek import ChatDeepSeek

# 同步调用
model.invoke("text")                  # str 输入
model.invoke([HumanMessage("text")])  # 消息列表输入

# 流式
for chunk in model.stream("text"): ...

# 批量
model.batch(["q1", "q2", "q3"])

# 异步
await model.ainvoke("text")
async for chunk in model.astream("text"): ...

# 工具绑定
model.bind_tools([tool1, tool2])

# 结构化输出
model.with_structured_output(MyModel)

# 链式调用（配合 LCEL）
chain = prompt | model | parser
chain.invoke({"key": "value"})
chain.stream({"key": "value"})
chain.astream_events({"key": "value"}, version="v2")
```

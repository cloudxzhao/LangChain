# 03_tools — 工具定义

> **阶段定位**：掌握用 `@tool` 装饰器定义工具，让模型能够调用外部函数、获取实时信息。
> **对应代码**：`03_tools/` 目录下 3 个示例文件。

---

## 一、知识地图

```
01_tool_basics.py               → @tool 基础 + bind_tools + 手动执行
02_tool_advanced.py             → Pydantic 参数 / 并行调用 / 错误处理 / 复杂参数
03_async_tools_and_injection.py → async 工具 / StructuredTool / BaseTool / InjectedToolArg
```

---

## 二、核心知识点

### 2.1 @tool 装饰器 — 函数即工具

函数名 + 参数类型注解 + docstring = 自动生成工具 Schema：

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """将两个数相加"""
    return a + b

# 工具自动拥有：
add.name        # "add"
add.description # "将两个数相加"
add.args        # {"a": {"type": "integer"}, "b": {"type": "integer"}}
```

**三条规则**：
1. 函数名 → 工具名
2. 类型注解 → 参数 Schema
3. **docstring → 工具描述**（最重要！模型根据描述决定是否调用）

### 2.2 bind_tools — 工具注册给模型

```python
model_with_tools = model.bind_tools([add, multiply, get_weather])

response = model_with_tools.invoke([HumanMessage("计算 123+456")])

# 模型不直接计算，而是返回 tool_calls：
print(response.tool_calls)
# [{"name": "add", "args": {"a": 123, "b": 456}, "id": "call_xxx"}]
```

### 2.3 工具调用完整流程

```
User → model.bind_tools(tools).invoke()
    → 模型返回 AIMessage(tool_calls=[...])
    → 手动执行工具: tool.invoke(tc["args"])
    → 结果包装成 ToolMessage(content=result, tool_call_id=tc["id"])
    → model.invoke(messages + [ToolMessage])
    → 模型基于工具结果生成最终回答
```

```python
# 完整示例
messages = [HumanMessage("北京天气怎么样？算 3*7")]
response = model_with_tools.invoke(messages)
messages.append(response)

for tc in response.tool_calls:
    fn = tools_map[tc["name"]]
    result = fn.invoke(tc["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

final = model_with_tools.invoke(messages)
print(final.content)  # 模型综合工具结果回答
```

**注意**：LangGraph 的 `ToolNode` 自动完成上述循环，手动管理主要在 Agent 自定义场景。

### 2.4 Pydantic args_schema — 复杂参数定义

```python
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="搜索关键词")
    limit: int = Field(default=10, description="结果数")

@tool(args_schema=SearchInput)
def search_web(query: str, limit: int = 10) -> list[str]:
    """搜索网络"""
    ...
```

甚至可以嵌套：
```python
class Address(BaseModel):
    street: str
    city: str
    zipcode: str

class OrderInput(BaseModel):
    product: str
    quantity: int = Field(ge=1, le=100)
    shipping_address: Address   # ← 嵌套

@tool(args_schema=OrderInput)
def create_order(product: str, quantity: int, shipping_address: Address) -> str:
    """创建订单"""
    ...
```

### 2.5 三种工具定义方式

| 方式 | 代码量 | 灵活性 | 适用 |
|------|--------|--------|------|
| `@tool` 装饰器 | 最少 | 中 | 绝大多数场景 |
| `StructuredTool.from_function()` | 少 | 高 | 包装已有函数 |
| `BaseTool` 子类 | 多 | 最高 | 复杂逻辑/状态管理 |

```python
# 方式一：@tool 装饰器
@tool
def my_tool(x: int) -> str: ...

# 方式二：StructuredTool.from_function()
tool = StructuredTool.from_function(
    func=my_func,
    name="my_tool",
    description="...",
    args_schema=MyInput,
)

# 方式三：BaseTool 子类
class MyTool(BaseTool):
    name = "my_tool"
    description = "..."
    args_schema = MyInput
    def _run(self, x: int) -> str: ...
```

### 2.6 错误处理

工具执行出错时，**不要吞异常**，把错误包装成 ToolMessage 返回给模型，模型能基于错误信息调整：

```python
try:
    result = fn.invoke(tc["args"])
except Exception as e:
    result = f"执行失败: {e}"
messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
# 模型会看到错误并尝试修正，比如换参数、换工具
```

### 2.7 async 工具

```python
@tool
async def fetch_data(url: str) -> str:
    """异步获取URL数据"""
    import aiohttp
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            return await resp.text()

# 异步调用
result = await fetch_data.ainvoke({"url": "https://api.example.com"})
```

### 2.8 并行工具调用

模型可以一次性决定调用多个工具（有多个 tool_calls），按顺序执行即可：

```python
response = model_with_tools.invoke(messages)
for tc in response.tool_calls:   # 可能 1~N 个
    result = tools_map[tc["name"]].invoke(tc["args"])
    messages.append(ToolMessage(str(result), tool_call_id=tc["id"]))
```

### 2.9 InjectedToolArg

标记"系统注入"的参数，不暴露给模型的 Schema：

```python
@tool
def get_user_profile(
    user_id: str,
    caller_name: str = InjectedToolArg(),  # 模型看不到此参数
) -> str:
    return f"用户{user_id}信息（调用者: {caller_name}）"
```

适用于日志追踪、权限校验等横切关注点。

---

## 三、与前后模块的关系

```
02_OutputParser → parser 解析模型输出
03_tools（本模块）→ 让模型"长出手脚"
    ↓
04_LCEL   → chain 中嵌套工具调用
06_Agent  → LangGraph 自动化工具调用循环（ToolNode）
```

---

## 四、核心 API 速查

```python
# 工具定义
from langchain_core.tools import tool, StructuredTool, BaseTool, InjectedToolArg

# 工具绑定
model_with_tools = model.bind_tools([tool1, tool2])

# 执行
tool.invoke({"arg1": val1, "arg2": val2})        # 同步
await tool.ainvoke({"arg1": val1, "arg2": val2}) # 异步

# 消息类型
from langchain_core.messages import ToolMessage
ToolMessage(content=str(result), tool_call_id=tc["id"])

# 工具节点（LangGraph）
from langgraph.prebuilt import ToolNode
tool_node = ToolNode([tool1, tool2])
```

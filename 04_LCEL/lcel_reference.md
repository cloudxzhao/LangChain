# LCEL (LangChain Expression Language) 参考

## 一、什么是 LCEL

LCEL 是 LangChain 的声明式组合语法，核心就是 **`|` 操作符**——把多个 Runnable 组件串联成一条链，前一个的输出自动成为后一个的输入。

```python
chain = prompt | model | parser
# 等价于：
chain = prompt.pipe(model).pipe(parser)

# 执行时数据流：
# prompt.invoke(x)  →  ChatPromptValue
# model.invoke(...)  →  AIMessage
# parser.invoke(...) →  str
```

## 二、所有 Runnable 组件

| 组件 | 作用 | 输入 → 输出 |
|------|------|-------------|
| `ChatPromptTemplate` | 渲染模板 | `dict` → `ChatPromptValue` |
| `ChatModel` | 调用模型 | `ChatPromptValue / str / list` → `AIMessage` |
| `StrOutputParser` | 提取文本 | `AIMessage` → `str` |
| `RunnablePassthrough` | 原样透传 | `any` → `any` |
| `.assign()` | 添加字段 | `dict` → `dict`（保留原字段） |
| `RunnableParallel` | 并行执行 | `dict` → `dict`（多路输出） |
| `RunnableLambda` | 函数包装 | `any` → `any` |
| `RunnableBranch` | 条件分支 | `dict` → `any`（按条件选路径） |
| `RunnableWithFallbacks` | 错误回退 | `any` → `any`（主链失败走备用） |

## 三、核心用法详解

### 3.1 RunnablePassthrough — 透传

```python
from langchain_core.runnables import RunnablePassthrough

# 输入什么就输出什么
RunnablePassthrough().invoke({"a": 1})  # → {"a": 1}
```

### 3.2 .assign() — 添加字段

```python
# 保留原字段，新增或覆盖指定字段
chain = RunnablePassthrough.assign(
    greeting=lambda x: f"你好，请介绍{x['topic']}",
    doubled=lambda x: x["count"] * 2,
)

chain.invoke({"topic": "Python", "count": 5})
# → {"topic": "Python", "count": 5, "greeting": "你好，请介绍Python", "doubled": 10}

# assign 的值可以是另一个链
chain = RunnablePassthrough.assign(
    summary=prompt | model | StrOutputParser(),
)
```

### 3.3 RunnableParallel — 并行

```python
chain = RunnableParallel(
    story=write_story_chain,    # 同时执行
    poem=write_poem_chain,      # 同时执行
)

result = chain.invoke({"topic": "大海"})
# result["story"] = "..."
# result["poem"] = "..."
```

`RunnableParallel` 和 `.assign()` 的区别：

| | RunnableParallel | .assign() |
|---|---|---|
| 是否保留原字段 | 否，只保留指定的 key | 是 |
| 适用场景 | 从零构造 dict | 在已有 dict 上追加 |

### 3.4 RunnableLambda — 函数即节点

```python
from langchain_core.runnables import RunnableLambda

def count_words(text: str) -> dict:
    return {"text": text, "count": len(text)}

chain = prompt | model | StrOutputParser() | RunnableLambda(count_words)
# 输入:  {"topic": "Python"}
# 输出:  {"text": "Python是...", "count": 50}
```

### 3.5 RunnableBranch — 条件分支

```python
branch = RunnableBranch(
    (lambda x: x["lang"] == "zh", chinese_chain),   # 条件1 → 路径1
    (lambda x: x["lang"] == "en", english_chain),    # 条件2 → 路径2
    default_chain,                                     # 默认路径
)

chain = RunnablePassthrough.assign(
    response=branch,
)
```

## 四、RunnableParallel 与 .assign() 的核心区别

这是最容易混淆的地方。用一句话总结：

- **`.assign()`** = 在原有 dict **追加**新字段，原字段不动
- **`RunnableParallel`** = **新建** dict，只包含指定的 key

```python
input_data = {"topic": "Python", "style": "poetry"}

# .assign() — 保留原字段
RunnablePassthrough.assign(result=some_chain).invoke(input_data)
# → {"topic": "Python", "style": "poetry", "result": "..."}

# RunnableParallel — 抛弃原字段
RunnableParallel(result=some_chain).invoke(input_data)
# → {"result": "..."}
```

## 五、三种调用方式

```python
chain = prompt | model | StrOutputParser()

# 1. 单次调用
chain.invoke({"topic": "Python"})         # → str

# 2. 流式输出
for chunk in chain.stream({"topic": "Python"}):
    print(chunk, end="")                   # → 逐字输出

# 3. 批量处理
chain.batch([{"topic": "Python"}, {"topic": "Java"}])
# → ["结果1", "结果2"]
```

## 六、chain 的调试

```python
chain = prompt | model | StrOutputParser()

# 查看内部结构
list(chain.steps)        # → [ChatPromptTemplate, ChatDeepSeek, StrOutputParser]
chain.steps[0]           # → 第一步
```

## 七、常见错误

```
# ❌ 错误：prompt 需要 dict，但传了字符串
chain.invoke("hello")

# ❌ 错误：prompt 缺少必需变量
chain.invoke({})

# ✅ 正确：prompt 需要什么字段就传什么
chain.invoke({"topic": "hello"})
```

## 八、什么时候用什么

| 场景 | 方案 |
|------|------|
| 需要链式调用模型 | `prompt \| model \| parser` |
| 需要保留原始输入 | `.assign()` |
| 需要并行执行多条链 | `RunnableParallel` |
| 需要插入自定义逻辑 | `RunnableLambda` |
| 需要条件路由 | `RunnableBranch` |
| 需要流式输出 | `.stream()` |
| 需要批量处理 | `.batch()` |

# 04_LCEL — LangChain 表达式语言

> **阶段定位**：掌握 `|` 管道符串联组件，理解"一切皆 Runnable"的核心哲学。
> **对应代码**：`04_LCEL/` 目录下 3 个示例文件。

---

## 一、知识地图

```
01_lcel_basics.py       → pipe / assign / parallel / lambda / branch
02_lcel_advanced.py      → stream / batch / 链结构 / 自定义节点 / 组合实战
03_lcel_production.py    → Config / fallbacks / retry / listeners / @chain 装饰器
```

---

## 二、核心知识点

### 2.1 核心哲学：一切皆 Runnable

Prompt 是 Runnable，Model 是 Runnable，Parser 是 Runnable：
```python
chain = prompt | model | parser
# prompt 的输出 自动成为 model 的输入
# model 的输出 自动成为 parser 的输入
```

### 2.2 RunnablePassthrough — 数据透传

```python
# 什么都不做，直接传递
RunnablePassthrough().invoke({"a": 1})  # → {"a": 1}

# .assign() — 保留原有字段，添加新字段
RunnablePassthrough.assign(
    new_field=lambda x: f"生成: {x['old']}",
).invoke({"old": "hello"})
# → {"old": "hello", "new_field": "生成: hello"}
```

**最实用场景**：RAG 链中保留原始问题同时获取检索结果：
```python
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt | model | parser
)
```

### 2.3 RunnableParallel — 并行执行

多条链同时运行，结果合并成 dict：

```python
chain = RunnableParallel(
    story=write_story_chain,
    poem=write_poem_chain,
)
result = chain.invoke({"topic": "大海"})
# → {"story": "...", "poem": "..."}
```

等价写法：`chain = RunnableParallel({"story": story_chain, "poem": poem_chain})`

### 2.4 RunnableLambda — 函数即节点

任何普通 Python 函数都可以变成链的一环：

```python
def count_words(text: str) -> dict:
    return {"text": text, "word_count": len(text)}

chain = prompt | model | StrOutputParser() | RunnableLambda(count_words)
result = chain.invoke({"topic": "Python"})
# → {"text": "Python是...", "word_count": 15}
```

### 2.5 RunnableBranch — 条件路由

根据输入动态选择不同的下游链：

```python
branch = RunnableBranch(
    (lambda x: x["style"] == "poetry", poetry_chain),
    (lambda x: x["style"] == "history", history_chain),
    default_chain,  # 都不匹配时的默认
)
```

### 2.6 .pipe() 等价于 `|`

```python
chain_a = prompt.pipe(model, parser)
chain_b = prompt | model | parser
# 两者完全等价
```

### 2.7 链的内部结构

```python
chain = prompt | model | StrOutputParser()
for step in chain.steps:
    print(step.__class__.__name__)
# → ChatPromptTemplate → ChatDeepSeek → StrOutputParser
```

### 2.8 生产级特性

#### RunnableConfig — 传递追踪元数据
```python
chain.invoke(
    {"topic": "Python"},
    config=RunnableConfig(
        tags=["production"],
        metadata={"user_id": "123"},
        run_name="intro_chain",
    ),
)
```

#### with_fallbacks — 主备切换
```python
robust_chain = primary_chain.with_fallbacks([backup_chain])
# primary 正常 → 用 primary
# primary 抛异常 → 自动切 backup
```

#### with_retry — 自动重试
```python
robust_node = flaky_node.with_retry(
    stop_after_attempt=3,
    wait_exponential_multiplier=100,  # 100ms→200ms→400ms
)
```

#### with_listeners — 生命周期监控
```python
chain.with_listeners(
    on_start=lambda r: print(f"开始"),
    on_end=lambda r: print(f"结束: {r['output']}"),
    on_error=lambda e: print(f"错误: {e}"),
)
```

#### @chain 装饰器 — 自定义链
```python
@chain
def my_chain(inputs: dict) -> dict:
    step1 = step1_chain.invoke(inputs)
    step2 = step2_chain.invoke(step1)
    return {"result": step2}

# 自动获得 Runnable 的完整接口：.invoke/.stream/.batch/.with_fallbacks()...
```

---

## 三、Runnable 速查表

| Runnable 类型 | 用途 | 典型场景 |
|--------------|------|----------|
| `RunnablePassthrough` | 数据透传 | RAG 中保留原始问题 |
| `.assign()` | 添加字段 | 逐步丰富数据字典 |
| `RunnableParallel` | 并行执行 | 同时写诗+写故事 |
| `RunnableLambda` | 函数节点 | 自定义处理逻辑 |
| `RunnableBranch` | 条件分支 | 不同风格走不同链 |
| `@chain` 装饰器 | 自定义链 | 复杂的多步骤逻辑 |

---

## 四、关键设计决策

1. **首选 `|` 而不是 `.pipe()`**：`|` 是 Python 原生的可读性更好的语法。
2. **小而精的 RunnableLambda**：每个 Lambda 做好一件事，不要写大杂烩。
3. **复杂逻辑用 @chain**：多个 invoke 串联的流程用 @chain 封装。

---

## 五、与前后模块的关系

```
03_tools → 工具定义
04_LCEL（本模块）→ 用 | 把 prompt + model + tools + parser 串起来
    ↓
05_Retrieval → RAG 链是 LCEL 的重要应用
06_Agent     → Agent 节点的 call_model 函数本质也是链
```

---

## 六、核心 API 速查

```python
from langchain_core.runnables import (
    RunnablePassthrough,   # 透传
    RunnableParallel,      # 并行
    RunnableLambda,        # 函数节点
    RunnableBranch,        # 条件分支
    RunnableConfig,        # 配置
    chain,                 # @chain 装饰器
)

# 基础链
chain = prompt | model | StrOutputParser()

# 并行 + 合并
chain = (
    RunnableParallel(a=chain_a, b=chain_b)
    | RunnableLambda(merge)
)

# 生产级
chain = (
    base_chain
    .with_fallbacks([backup_chain])
    .with_retry(stop_after_attempt=3)
    .with_listeners(on_end=logger)
)
```

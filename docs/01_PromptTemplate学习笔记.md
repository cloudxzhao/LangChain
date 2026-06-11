# 01_PromptTemplate — 提示模板

> **阶段定位**：学会用模板动态构造 prompt，替换硬编码的字符串拼接。
> **对应代码**：`01_PromptTemplate/` 目录下 2 个示例文件。

---

## 一、知识地图

```
01_chat_prompt_template.py  → ChatPromptTemplate + MessagesPlaceholder + partial
02_few_shot_prompt.py       → Few-Shot 提示（给模型几个范例）
```

---

## 二、核心知识点

### 2.1 ChatPromptTemplate.from_messages() — 最常用

用 `(role, 模板字符串)` 元组定义多消息模板：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，回答不超过20个字"),
    ("human", "{input}"),
])

# 渲染：填充变量
value = prompt.invoke({"role": "历史老师", "input": "介绍秦始皇"})
# → ChatPromptValue(messages=[
#       SystemMessage("你是一个历史老师，回答不超过20个字"),
#       HumanMessage("介绍秦始皇"),
#   ])

# 直接和模型组成 chain
chain = prompt | model
result = chain.invoke({"role": "历史老师", "input": "介绍秦始皇"})
```

**关键理解**：`prompt.invoke()` 返回的不是字符串，是 `ChatPromptValue`（消息列表），然后 `model.invoke()` 接收消息列表。

### 2.2 PromptTemplate — 单字符串模板

不需要多消息格式时（如翻译、摘要），用更简单的 PromptTemplate：

```python
from langchain_core.prompts import PromptTemplate

single = PromptTemplate.from_template("翻译成{target_lang}: {text}")
single.invoke({"target_lang": "英文", "text": "你好"})
# → StringPromptValue(text="翻译成英文: 你好")
```

### 2.3 MessagesPlaceholder — 历史消息插槽

模板中给历史消息预留位置，实际调用时填充：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是友好的助手"),
    MessagesPlaceholder(variable_name="history"),  # ← 插槽
    ("human", "{input}"),
])

history = [
    HumanMessage("我叫小明"),
    AIMessage("你好小明！"),
]

prompt.invoke({"history": history, "input": "我叫什么名字？"})
# → 5条消息: system + 2条历史 + human
```

**为什么重要**：手动多轮对话（00_model_io/05）里要每次手动拼接列表，这里用模板自动化。

### 2.4 partial() — 预设部分变量

有些变量在创建模板时就确定了，不希望每次 invoke 都传：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "你用{style}风格回答"),
    ("human", "{input}"),
]).partial(style="诗意的")
# 之后 invoke 只需要传 input，style 已固定

prompt.invoke({"input": "介绍Python"})
```

### 2.5 Few-Shot Prompting — 范例驱动

给模型几个"输入→输出"范例，让模型模仿格式回答。

**手动方式**：直接写在 system prompt 里：
```python
("system", """翻译范例：
猫 → 🐱 Cat (Cats sleep 16h/day!)
狗 → 🐶 Dog (Dogs smell 1000x better!)

请按同样格式翻译。""")
```

**结构化方式**：`FewShotChatMessagePromptTemplate`：
```python
examples = [
    {"input": "你好", "output": "Hello"},
    {"input": "再见", "output": "Goodbye"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

fewshot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是翻译助手。"),
    fewshot,                          # ← 示例插入这里
    ("human", "{input}"),
])
```

**效果对比**：有 few-shot 的翻译更一致、格式更可控。

**进阶玩法**：SemanticSimilarityExampleSelector — 从大量示例中自动选出和当前输入最相似的几个（需要向量检索，见 05_Retrieval）。

---

## 三、关键设计决策

1. **ChatPromptTemplate vs PromptTemplate**：对话类应用用前者，翻译/摘要等用后者。
2. **MessagesPlaceholder vs 手动拼接**：模板内嵌历史更清晰，但需要提前设计好参数。
3. **Few-shot 选型**：≤5 个固定示例 → `FewShotChatMessagePromptTemplate`，动态大量示例 → `SemanticSimilarityExampleSelector`。

---

## 四、与前后模块的关系

```
00_model_io  → 提供了模型调用和消息类型
    ↓
01_PromptTemplate（本模块）→ 用模板替代硬编码字符串
    ↓
02_OutputParser → prompt 负责 IN，parser 负责 OUT
04_LCEL        → prompt | model | parser 串成完整链
```

---

## 五、核心 API 速查

```python
from langchain_core.prompts import (
    ChatPromptTemplate,         # 多消息模板
    PromptTemplate,             # 单字符串模板
    MessagesPlaceholder,        # 历史消息占位
    FewShotChatMessagePromptTemplate,  # 范例模板
)

# 基础用法
prompt = ChatPromptTemplate.from_messages([
    ("system", "{instruction}"),
    ("human", "{input}"),
])

# 渲染
prompt.invoke({"instruction": "...", "input": "..."})  # → ChatPromptValue
prompt.format(instruction="...", input="...")          # → str (旧式)

# 部分变量
prompt.partial(instruction="固定值")

# 链式
chain = prompt | model | StrOutputParser()
```

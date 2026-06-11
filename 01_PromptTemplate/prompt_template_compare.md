# LangChain PromptTemplate 完全指南

当前版本 `langchain_core` 中所有 PromptTemplate 相关类一览。

## 一、分类总览

| 类别 | 类名 | 用途 | 推荐度 |
|------|------|------|--------|
| **基础模板** | `PromptTemplate` | 单字符串模板 | ⭐⭐⭐⭐⭐ |
| | `ChatPromptTemplate` | 多消息对话模板 | ⭐⭐⭐⭐⭐ |
| **消息角色模板** | `SystemMessagePromptTemplate` | system 消息 | ⭐⭐⭐ |
| | `HumanMessagePromptTemplate` | human 消息 | ⭐⭐⭐ |
| | `AIMessagePromptTemplate` | ai 消息 | ⭐⭐⭐ |
| | `ChatMessagePromptTemplate` | 自定义角色消息 | ⭐⭐ |
| **占位符** | `MessagesPlaceholder` | 消息列表注入 | ⭐⭐⭐⭐⭐ |
| **少样本模板** | `FewShotPromptTemplate` | 字符串版少样本 | ⭐⭐⭐ |
| | `FewShotChatMessagePromptTemplate` | 对话版少样本 | ⭐⭐⭐ |
| | `FewShotPromptWithTemplates` | 高级少样本（支持多种模板） | ⭐⭐ |
| **辅助** | `DictPromptTemplate` | 仅输出 dict 的容器 | ⭐ |
| | `StringPromptTemplate` | PromptTemplate 基类 | 不直接使用 |
| | `BaseChatPromptTemplate` | ChatPromptTemplate 基类 | 不直接使用 |

---

## 二、基础模板详解

### 2.1 PromptTemplate — 单字符串模板

```python
from langchain_core.prompts import PromptTemplate

# 推荐：from_template（自动解析变量）
prompt = PromptTemplate.from_template("翻译成{lang}: {text}")
print(prompt.input_variables)  # ['lang', 'text']

# 结果类型：StringPromptValue
val = prompt.invoke({"lang": "英文", "text": "你好"})
print(type(val).__name__)      # StringPromptValue
print(val.text)                # 翻译成英文: 你好

# 支持不同模板语法
PromptTemplate.from_template("{{var}}", template_format="jinja2")
PromptTemplate.from_template("{{var}}", template_format="mustache")
```

### 2.2 ChatPromptTemplate — 多消息对话模板

```python
from langchain_core.prompts import ChatPromptTemplate

# 方式一：from_messages（推荐）
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}"),
    ("human", "{input}"),
])

# 方式二：from_template（自动根据前缀解析角色）
prompt = ChatPromptTemplate.from_template("""
system: 你是一个{role}
human: {input}
""")

# 方式三：直接传入消息对象
from langchain_core.messages import SystemMessage, HumanMessage
prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个{role}"),
    HumanMessage(content="{input}"),
])

# 结果类型：ChatPromptValue
val = prompt.invoke({"role": "助手", "input": "你好"})
print(type(val).__name__)      # ChatPromptValue
print(val.to_messages())       # [SystemMessage, HumanMessage]
```

---

## 三、消息角色模板

每个消息角色都有对应的 `XxxMessagePromptTemplate`，本质上是 `from_messages` 元组语法的完整写法：

```python
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    ChatMessagePromptTemplate,
)

# 这两种写法完全等价
ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}"),
    ("human", "{input}"),
])

ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template("你是一个{role}"),
    HumanMessagePromptTemplate.from_template("{input}"),
])
```

**实际开发中直接用 `("role", "template")` 元组就够了**，不需要单独引入 XxxMessagePromptTemplate。元组语法更简洁，功能完全相同。

---

## 四、MessagesPlaceholder — 消息列表占位

在模板的指定位置注入**消息对象列表**，而不是把列表序列化成字符串。

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 完整写法
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是助手"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 元组简写（推荐，功能完全相同）
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是助手"),
    ("placeholder", "{history}"),
    ("human", "{input}"),
])

# 注入消息列表
from langchain_core.messages import HumanMessage, AIMessage
val = prompt.invoke({
    "history": [
        HumanMessage(content="我叫小明"),
        AIMessage(content="你好小明"),
    ],
    "input": "我叫什么？",
})
print(val.to_messages())
# [SystemMessage, HumanMessage("我叫小明"), AIMessage("你好小明"), HumanMessage("我叫什么？")]

# MessagesPlaceholder 与普通变量的区别：
# 用 {history} = 字符串占位 → 模型看到一条合并后的文本，丢失角色结构
# 用 placeholder → 模型看到多条独立消息，保留 human/ai 角色
```

### 参数

- `variable_name` — 对应的字典 key
- `optional=True` — 如果变量不存在，跳过不报错（默认 `False` 会抛错）

---

## 五、少样本模板（Few-Shot）

### 5.1 FewShotPromptTemplate — 字符串版

给模型展示几个例子，引导输出格式。

```python
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"word": "开心", "antonym": "难过"},
    {"word": "高", "antonym": "矮"},
]

example_prompt = PromptTemplate.from_template("输入: {word}\n反义词: {antonym}")

prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="请输出每个词的反义词：",
    suffix="输入: {word}\n反义词:",
    input_variables=["word"],
)

print(prompt.format(word="快"))
# 请输出每个词的反义词：
# 输入: 开心
# 反义词: 难过
#
# 输入: 高
# 反义词: 矮
#
# 输入: 快
# 反义词:
```

### 5.2 FewShotChatMessagePromptTemplate — 对话版

```python
from langchain_core.prompts import (
    FewShotChatMessagePromptTemplate,
    ChatPromptTemplate,
)

examples = [
    {"input": "开心", "output": "难过"},
    {"input": "高", "output": "矮"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "请输出反义词"),
    few_shot_prompt,
    ("human", "{input}"),
])

val = final_prompt.invoke({"input": "快"})
print(val.to_messages())
# [SystemMessage, HumanMessage("开心"), AIMessage("难过"), HumanMessage("高"), AIMessage("矮"), HumanMessage("快")]
```

### 5.3 动态例子选择

```python
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings

selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=OpenAIEmbeddings(),
    k=2,  # 只选最相似的 2 个
)

prompt = FewShotPromptTemplate(
    example_selector=selector,  # 替代 static examples
    example_prompt=example_prompt,
    prefix=prefix,
    suffix=suffix,
    input_variables=["input"],
)
```

---

## 六、DictPromptTemplate — 字典容器

极少用到，仅作为容器保留。不接受变量，只输出固定的 dict。

```python
from langchain_core.prompts import DictPromptTemplate
prompt = DictPromptTemplate.from_template({"key": "value"})
```

---

## 七、总结：实际开发用哪些

| 优先级 | 类 | 使用场景 |
|--------|-----|---------|
| **必用** | `ChatPromptTemplate` | 所有对话场景 |
| **必用** | `MessagesPlaceholder` | 消息历史占位 |
| **常用** | `PromptTemplate` | 简单文本生成（翻译、摘要等） |
| **按需** | `FewShotChatMessagePromptTemplate` | 需要给模型展示例子时 |
| **按需** | `FewShotPromptTemplate` | 非对话模型少样本 |
| **避免** | 单独的 `XxxMessagePromptTemplate` | 用 `("role", "template")` 元组替代 |
| **无需** | `DictPromptTemplate` | 实际用不到 |

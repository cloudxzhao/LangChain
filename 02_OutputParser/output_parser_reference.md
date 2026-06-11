# LangChain OutputParser 完全参考

## 一、分类总览

| 解析器 | 输出类型 | 用途 | 推荐度 |
|--------|----------|------|--------|
| `StrOutputParser` | `str` | 从 AIMessage 提取纯文本 | ⭐⭐⭐⭐⭐ |
| `JsonOutputParser` | `dict` | 解析 JSON 输出 | ⭐⭐⭐⭐⭐ |
| `PydanticOutputParser` | `BaseModel` | 按 Pydantic Schema 校验并返回模型 | ⭐⭐⭐⭐⭐ |
| `CommaSeparatedListOutputParser` | `list[str]` | 逗号分隔的列表 | ⭐⭐⭐ |
| `MarkdownListOutputParser` | `list[str]` | Markdown 列表解析 | ⭐⭐ |
| `NumberedListOutputParser` | `list[str]` | 编号列表解析 | ⭐⭐ |
| `XMLOutputParser` | `dict` | 解析 XML | ⭐⭐ |
| `SimpleJsonOutputParser` | `dict` | 流式 JSON 解析 | ⭐⭐ |
| `JsonOutputToolsParser` | `list[dict]` | 解析工具调用参数 | ⭐⭐⭐ |
| `PydanticToolsParser` | `list[BaseModel]` | 工具调用的 Pydantic 解析 | ⭐⭐⭐ |

## 二、核心概念

### 2.1 Parser 在 Chain 中的位置

```
prompt → model → parser
                  │
         prompt → ChatPromptValue
         model  → AIMessage
         parser → str / dict / BaseModel / list
```

不带 parser 时，chain 返回 `AIMessage`，你需要手动 `.content` 取文本。加上 parser 后自动转换。

### 2.2 Parser 的本质

解析器只做一件事：**解析 `AIMessage` 的文本内容**。

```python
# StrOutputParser 内部逻辑
class StrOutputParser:
    def parse(self, text: str) -> str:
        return str(text)  # 提取 content

# JsonOutputParser 内部逻辑
class JsonOutputParser:
    def parse(self, text: str) -> dict:
        return json.loads(text)  # 解码 JSON

# PydanticOutputParser 内部逻辑
class PydanticOutputParser:
    def parse(self, text: str) -> BaseModel:
        json_dict = json.loads(text)         # 1. 先解析 JSON
        return self.pydantic_object(**json_dict)  # 2. 校验并构建模型
```

### 2.3 为什么嵌套 parser 时用 `|` 可以串联？

所有 parser 都实现了 `Runnable` 接口（`.invoke()`），所以可以和 prompt、model 用 `|` 串联。

```python
chain = prompt | model | parser
# 等价于：
chain = prompt | model | parser
# prompt.invoke → ChatPromptValue
# model.invoke → AIMessage
# parser.invoke → 最终结果
```

## 三、各个 Parser 详解

### 3.1 StrOutputParser — 文本提取

```python
from langchain_core.output_parsers import StrOutputParser

# 最基本的 chain
chain = prompt | model | StrOutputParser()
result = chain.invoke({"input": "你好"})
# result 是 str，不是 AIMessage

# 对比：
model.invoke(...)                    # → AIMessage
(model | StrOutputParser()).invoke(...)  # → str
```

### 3.2 JsonOutputParser — JSON 解析

```python
from langchain_core.output_parsers import JsonOutputParser

chain = prompt | model | JsonOutputParser()
result = chain.invoke(...)
# result 是 dict，可以直接用 result["key"] 访问
```

注意：模型输出可能包含 markdown 代码块标记（```json ... ```），`JsonOutputParser` 会自动去除。

### 3.3 PydanticOutputParser — 结构化输出

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Book(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")

parser = PydanticOutputParser(pydantic_object=Book)

# 重要：必须把 format_instructions 传给模型
prompt = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "{input}"),
])

chain = prompt | model | parser
book = chain.invoke({
    "input": "推荐一本 Python 书",
    "format_instructions": parser.get_format_instructions(),
})
# book 是 Book 实例：book.title, book.author, book.year
```

关键点：

| 要素 | 说明 |
|------|------|
| `Field(description=...)` | 描述字段含义，模型据此决定输出什么 |
| `parser.get_format_instructions()` | 自动生成 JSON Schema 说明，需要传给模型 |
| 嵌套模型 | Pydantic 字段可以是另一个 BaseModel，递归生成 Schema |
| `list[T]` | 字段可以是列表，Schema 自动标明 `"type": "array"` |
| `Optional[T]` | 模型可以不输出该字段 |
| `Literal["a","b"]` | 限定字段只能取某些值 |
| `@field_validator` | 自定义校验规则 |

### 3.4 列表类 Parser

```python
from langchain_core.output_parsers import (
    CommaSeparatedListOutputParser,  # 按逗号分割
    MarkdownListOutputParser,        # 按 - 或 * 分割
    NumberedListOutputParser,        # 按数字编号分割
)

# CommaSeparatedListOutputParser
chain = prompt | model | CommaSeparatedListOutputParser()
# 模型输出: "苹果, 香蕉, 橘子"
# 结果:     ["苹果", "香蕉", "橘子"]

# MarkdownListOutputParser
chain = prompt | model | MarkdownListOutputParser()
# 模型输出: "- 苹果\n- 香蕉\n- 橘子"
# 结果:     ["苹果", "香蕉", "橘子"]
```

## 四、进阶话题

### 4.1 解析失败时

`PydanticOutputParser` 解析失败时会抛 `OutputParserException`：

```python
from langchain_core.exceptions import OutputParserException

try:
    result = chain.invoke({...})
except OutputParserException as e:
    print(f"解析失败: {e}")
    # 对策：重试、修改 prompt、用 OutputFixingParser 自动修复
```

### 4.2 format_instructions 实际长什么样

```
The output should be formatted as a JSON instance that conforms to
the JSON schema below.

Here is the output schema:
{"properties": {"title": {"description": "书名", ...}}, "required": [...]}
```

这是自动生成的，**不需要手动编写**。但必须通过 `{format_instructions}` 传给模型，否则模型不知道要输出什么结构。

### 4.3 Parser 选型决策链

```
需要结构化输出（dict / Model）？
  ├─ 是 → 有明确的 Pydantic Schema 定义？
  │        ├─ 是 → PydanticOutputParser（推荐）
  │        └─ 否 → JsonOutputParser（灵活）
  └─ 否 → 需要列表？
           ├─ 是 → CommaSeparatedListOutputParser
           └─ 否 → StrOutputParser（默认选择）
```

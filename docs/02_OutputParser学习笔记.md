# 02_OutputParser — 输出解析器

> **阶段定位**：把模型的原始文本输出转成结构化的 Python 对象，不再手动解析字符串。
> **对应代码**：`02_OutputParser/` 目录下 4 个示例文件。

---

## 一、知识地图

```
01_output_parser_basics.py      → Str / CommaSep / JSON / XML 内置解析器
02_pydantic_parser.py           → PydanticOutputParser（旧方式但兼容好）
03_pydantic_advanced.py         → 嵌套结构 / Optional / Enum / 校验 / 错误处理
04_with_structured_output.py    → 【1.x 推荐】with_structured_output + 容错
```

---

## 二、核心知识点

### 2.1 解析器本质

解析器 = `model.invoke()` 的包装器。流程：

```
用户输入 → Prompt → Model → AIMessage(原始输出) → Parser → 结构化数据
```

每个解析器都是 Runnable，可以 `.invoke()`，可以放到 `|` 链里。

### 2.2 内置解析器速览

| 解析器 | 输入 | 输出 | 适用 |
|--------|------|------|------|
| `StrOutputParser` | AIMessage | `str` | 所有场景的基础 |
| `CommaSeparatedListOutputParser` | AIMessage | `list[str]` | 让模型输出逗号分隔列表 |
| `JsonOutputParser` | AIMessage | `dict/list` | 让模型输出 JSON |
| `XMLOutputParser` | AIMessage | `dict` | 让模型输出 XML |
| `PydanticOutputParser` | AIMessage | `BaseModel` | 让模型按 Schema 输出（旧方式） |

**StrOutputParser 是最常用的**：用来从 AIMessage 中提取纯文本：
```python
chain = prompt | model | StrOutputParser()
result = chain.invoke({"topic": "Python"})
# → type(result) == str，而不是 AIMessage
```

### 2.3 PydanticOutputParser — 旧方式但功能全

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Book(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")
    rating: float = Field(description="评分", ge=0, le=10)

parser = PydanticOutputParser(pydantic_object=Book)

# 关键：format_instructions 会生成一段 JSON Schema 注入到 prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "{format_instructions}"),
    ("human", "推荐一本{topic}书"),
])

chain = prompt | model | parser
book = chain.invoke({
    "topic": "Python",
    "format_instructions": parser.get_format_instructions(),
})
# → book 是 Book 实例，book.title / book.author 直接使用
```

**Pydantic 高级能力**：
- **嵌套模型**：`Book.review: Review` — Review 本身也是 BaseModel
- **列表字段**：`tags: list[str]`、`chapters: list[Chapter]`
- **Optional**：`description: Optional[str] = None`
- **Literal/Enum**：`status: Literal["pending","shipped","delivered"]`
- **field_validator**：`@field_validator("price")` 自定义校验逻辑

### 2.4 with_structured_output() — 1.x 推荐方式

对比 PydanticOutputParser：

| | PydanticOutputParser | with_structured_output() |
|---|---|---|
| Schema 传���方式 | 写到 prompt 里（format_instructions） | API 层 native 传递 |
| 成功率 | 依赖模型遵守指令 | 更可靠（底层机制保证） |
| 多轮对话 | 需手动拼接 format_instructions | 原生支持 |
| 流式解析 | 不支持 | 原生支持 partial JSON |
| 代码量 | 多（需 format_instructions） | 少（一句搞定） |

```python
# 旧方式（4 步）
parser = PydanticOutputParser(pydantic_object=MyModel)
prompt = prompt.partial(format_instructions=parser.get_format_instructions())
chain = prompt | model | parser
result = chain.invoke({"input": "...", ...})

# 新方式（1 步）
structured_model = model.with_structured_output(MyModel)
result = structured_model.invoke("...")
```

### 2.5 容错机制

实际开发中模型输出格式可能不符合预期，两种应对：

**RetryOutputParser**：解析失败 → 带错误信息反馈给模型重试
```python
retry_parser = RetryOutputParser.from_llm(llm=model, parser=base_parser, max_retries=3)
result = retry_parser.parse_with_prompt(bad_output, prompt_value)
```

**OutputFixingParser**：解析失败 → 调用 LLM 自动修正格式
```python
fixing_parser = OutputFixingParser.from_llm(llm=model, parser=base_parser, max_retries=2)
result = fixing_parser.parse(bad_output)  # 自动纠错
```

---

## 三、关键设计决策

1. **新代码优先** `with_structured_output()`，旧代码兼容保留 `PydanticOutputParser`。
2. **简单场景用 StrOutputParser** + 自己 `json.loads()`，够用就简单。
3. **高可靠场景**：`with_structured_output()` + `OutputFixingParser` 双保险。

---

## 四、与前后模块的关系

```
01_PromptTemplate → prompt 负责构造输入
02_OutputParser（本模块）→ parser 负责解析输出
    ↓
03_tools  → 工具返回结构化数据给模型
04_LCEL   → prompt | model | parser 是 LCEL 最经典的三段式
```

---

## 五、核心 API 速查

```python
# 内置解析器
from langchain_core.output_parsers import (
    StrOutputParser,                  # AIMessage → str
    CommaSeparatedListOutputParser,   # AIMessage → list[str]
    JsonOutputParser,                 # AIMessage → dict
    XMLOutputParser,                  # AIMessage → dict
    PydanticOutputParser,             # AIMessage → BaseModel（旧）
)

# Pydantic 定义
from pydantic import BaseModel, Field, field_validator

# 容错
from langchain.output_parsers import RetryOutputParser
from langchain_core.output_parsers import OutputFixingParser

# 推荐方式（1.x）
structured_model = model.with_structured_output(MyModel)
structured_model = model.with_structured_output(list[MyModel])
```

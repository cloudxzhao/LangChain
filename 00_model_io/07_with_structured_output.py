"""
with_structured_output() — LangChain 1.x 推荐的结构化输出方式

对比三种方式：
  1. with_structured_output(method="json_schema") — 用 JSON Schema 约束模型输出
  2. with_structured_output(method="function_calling") — 用 tool calling 实现
  3. PydanticOutputParser（旧方式，02_OutputParser 中已讲）

核心优势：模型提供商原生支持，比 PydanticOutputParser 更可靠
"""
import json
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)

# ─── 1. Pydantic BaseModel 方式（最推荐）───
print("=" * 60)
print("1. with_structured_output + Pydantic BaseModel")
print("=" * 60)


class Joke(BaseModel):
    """ jokes for user request"""
    setup: str = Field(description="笑话的铺垫/问题")
    punchline: str = Field(description="笑话的包袱/笑点")
    rating: int = Field(description="搞笑程度 1-10", ge=1, le=10)


structured_model = model.with_structured_output(Joke)
result = structured_model.invoke("讲一个程序员的冷笑话")
print(f"  类型: {type(result).__name__} → Joke(BaseModel)")
print(f"  铺垫: {result.setup}")
print(f"  包袱: {result.punchline}")
print(f"  评分: {result.rating}/10")
print()


# ─── 2. 嵌套 Pydantic 结构 ───
print("=" * 60)
print("2. 嵌套结构 — 书评列表")
print("=" * 60)


class Review(BaseModel):
    score: float = Field(description="评分 1-10")
    summary: str = Field(description="一句话评价")


class BookReview(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")
    tags: list[str] = Field(description="3-5个标签")
    review: Review = Field(description="评分信息")


structured_model2 = model.with_structured_output(BookReview)
result2 = structured_model2.invoke("推荐一本关于 Python 设计模式的经典书")
print(f"  类型: {type(result2).__name__} → BookReview(BaseModel)")
print(f"  书名: 《{result2.title}》 — {result2.author} ({result2.year})")
print(f"  标签: {result2.tags}")
print(f"  评分: {result2.review.score}/10 — {result2.review.summary}")
print()


# ─── 3. 带系统提示的 structured output ───
print("=" * 60)
print("3. 传 system prompt 控制结构化输出风格")
print("=" * 60)


class Translation(BaseModel):
    original: str = Field(description="原文")
    translated: str = Field(description="翻译后的文本")
    target_language: str = Field(description="目标语言")


structured_model3 = model.with_structured_output(
    Translation,
    method="function_calling",  # DeepSeek 走 function calling 模式
)

messages = [
    SystemMessage(content="你是专业翻译，翻译要'信达雅'。"),
    HumanMessage(content="把这句话翻译成英文：千里之行，始于足下"),
]
result3 = structured_model3.invoke(messages)
print(f"  原文: {result3.original}")
print(f"  译文: {result3.translated}")
print(f"  目标语言: {result3.target_language}")
print()


# ─── 4. 列表输出：返回多个对象 ───
print("=" * 60)
print("4. 列表输出 — 一次返回多个结构化对象")
print("=" * 60)


class Person(BaseModel):
    name: str = Field(description="姓名")
    role: str = Field(description="角色")
    years_active: str = Field(description="活跃年份")


# 让外层是 list，内层是 Person
structured_model4 = model.with_structured_output(list[Person])
result4 = structured_model4.invoke("列出 Python 语言的 4 位关键创始人或重要贡献者")
print(f"  类型: {type(result4).__name__} → list[Person]")
for i, p in enumerate(result4):
    print(f"  [{i+1}] {p.name} — {p.role} ({p.years_active})")
print()


# ─── 5. Literal 枚举 + Optional 字段 ───
print("=" * 60)
print("5. Literal + Optional — 限定字段取值")
print("=" * 60)


class SentimentResult(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="情感倾向")
    confidence: float = Field(description="置信度 0.0~1.0", ge=0.0, le=1.0)
    keywords: list[str] = Field(description="关键词")
    reason: str = Field(description="判断理由")


structured_model5 = model.with_structured_output(SentimentResult)
result5 = structured_model5.invoke("这个产品的质量太差了，用了两天就坏了，客服也不理人")
print(f"  情感: {result5.sentiment}")
print(f"  置信度: {result5.confidence}")
print(f"  关键词: {result5.keywords}")
print(f"  理由: {result5.reason}")
print()


# ─── 6. 对比：with_structured_output vs PydanticOutputParser ───
print("=" * 60)
print("6. 对比总结")
print("=" * 60)
print("""
  ┌───────────────────────┬──────────────────────────────┬─────────────────────────┐
  │                       │ with_structured_output()     │ PydanticOutputParser    │
  ├───────────────────────┼──────────────────────────────┼─────────────────────────┤
  │ 原理                  │ 模型原生支持（tool_call/JSON）│ prompt中注入JSON Schema    │
  │ prompt 可见性          │ Schema 由 API 层传给模型      │ Schema 写在 prompt 里     │
  │ 成功率                │ 高（模型内部机制保证）         │ 依赖 prompt 遵守程度       │
  │ 支持默认值             │ ✓                            │ ✓                       │
  │ 支持嵌套/列表          │ ✓                            │ ✓                       │
  │ 多轮对话中工作          │ ✓ 原生                       │ 需要手动拼 format_instructions │
  │ 流式解析               │ ✓ 原生支持 partial JSON       │ 需额外处理               │
  │ LangChain 1.x 推荐度   │ ⭐⭐⭐ 首选                   │ ⭐⭐ 兼容保留            │
  └───────────────────────┴──────────────────────────────┴─────────────────────────┘

  建议：新代码优先用 with_structured_output()
""")

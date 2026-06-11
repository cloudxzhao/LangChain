"""
with_structured_output() vs PydanticOutputParser — 两种结构化输出方式对比

本模块承接 00_model_io/07 的 with_structured_output 用法，
重点放在 OutputParser 视角的对比和迁移。

还补充了两个内置解析器：
  - OutputFixingParser：解析失败时自动调用 LLM 修复
  - RetryOutputParser：解析失败时带反馈重试
"""
import json
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser,
    RetryOutputParser,
    OutputFixingParser,
)
from langchain.output_parsers import RetryOutputParser as LegacyRetryOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. PydanticOutputParser 旧方式（复习）───
print("=" * 60)
print("1. PydanticOutputParser — 旧方式复习")
print("=" * 60)


class Movie(BaseModel):
    title: str = Field(description="电影名")
    director: str = Field(description="导演")
    year: int = Field(description="上映年份")
    genres: list[str] = Field(description="类型标签")


parser = PydanticOutputParser(pydantic_object=Movie)
prompt = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "推荐一部{topic}经典电影"),
])

chain_old = prompt | model | parser
result = chain_old.invoke({
    "topic": "科幻",
    "format_instructions": parser.get_format_instructions(),
})
print(f"  PydanticOutputParser → Movie: {result.title} ({result.year})")
print(f"  需要手动注入 format_instructions，约 {len(parser.get_format_instructions())} 字符")
print()


# ─── 2. with_structured_output 新方式 — 对比 ───
print("=" * 60)
print("2. with_structured_output — 新方式")
print("=" * 60)

chain_new = model.with_structured_output(Movie)
result2 = chain_new.invoke("推荐一部科幻经典电影")
print(f"  with_structured_output → Movie: {result2.title} ({result2.year})")
print(f"  不需要 format_instructions，Schema 由 API 层传给模型")
print()


# ─── 3. RetryOutputParser — 解析失败自动重试 ───
print("=" * 60)
print("3. RetryOutputParser — 解析失败带反馈重试")
print("=" * 60)


class CodeReview(BaseModel):
    quality: str = Field(description="代码质量：优秀/良好/需改进")
    issues: list[str] = Field(description="发现的问题列表")
    suggestion: str = Field(description="改进建议")


# 用 PydanticOutputParser 做底层 parser，RetryOutputParser 做重试包装
base_parser = PydanticOutputParser(pydantic_object=CodeReview)
retry_parser = RetryOutputParser.from_llm(
    llm=model,
    parser=base_parser,
    max_retries=3,
)

prompt3 = ChatPromptTemplate.from_messages([
    ("system", "你是一个代码审查专家。\n{format_instructions}"),
    ("human", "{code}"),
])

# 先用基础链获取可能失败的输出
raw_chain = prompt3 | model
raw_output = raw_chain.invoke({
    "code": "def add(a,b): return a+b",
    "format_instructions": base_parser.get_format_instructions(),
})

# 尝试解析，失败就重试
try:
    result3 = retry_parser.parse_with_prompt(
        raw_output.content,
        prompt3.invoke({
            "code": "def add(a,b): return a+b",
            "format_instructions": base_parser.get_format_instructions(),
        }),
    )
    print(f"  质量: {result3.quality}")
    print(f"  问题: {result3.issues}")
    print(f"  建议: {result3.suggestion}")
except Exception as e:
    print(f"  解析失败: {e}")
print()


# ─── 4. OutputFixingParser — 用 LLM 自动修复错误的输出 ───
print("=" * 60)
print("4. OutputFixingParser — LLM 自动修复格式错误")
print("=" * 60)

fixing_parser = OutputFixingParser.from_llm(
    llm=model,
    parser=base_parser,
    max_retries=2,
)

# 模拟一段'接近正确但格式有瑕疵'的 JSON
bad_output = """{
    "quality": "需改进",
    "issues": "函数名不够描述性",
    "suggestion": "建议改名 add 为 add_numbers"
}"""  # issues 应该是 list[str] 但写了 string

try:
    result4 = fixing_parser.parse(bad_output)
    print(f"  输入  → issues 是 str 类型: '函数名不够描述性'")
    print(f"  修复后 → issues 变 list: {result4.issues}")
    print(f"  quality: {result4.quality}")
    print(f"  suggestion: {result4.suggestion}")
    print(f"  (OutputFixingParser 自动调用 LLM 把 issues 修正为正确格式)")
except Exception as e:
    print(f"  修复也失败: {e}")
print()


# ─── 5. 对比总结 ───
print("=" * 60)
print("5. 结构化输出方案全景对比")
print("=" * 60)
print("""
  ┌─────────────────────────┬──────────────┬────────────┬──────────────────────┐
  │ 方式                     │ 可靠性        │ 复杂度      │ 适用场景               │
  ├─────────────────────────┼──────────────┼────────────┼──────────────────────┤
  │ with_structured_output() │ ⭐⭐⭐ 最高   │ 低         │ 首选，模型支持原生的场景  │
  │ PydanticOutputParser     │ ⭐⭐ 一般     │ 中         │ 老项目兼容              │
  │ + RetryOutputParser     │ ⭐⭐⭐ 较高   │ 中         │ 需要容错，自动重试       │
  │ + OutputFixingParser    │ ⭐⭐⭐ 较高   │ 中         │ 模型输出格式轻微偏差时    │
  └─────────────────────────┴──────────────┴────────────┴──────────────────────┘

  建议组合：
    新项目 → with_structured_output()
    旧项目 → PydanticOutputParser + RetryOutputParser（兜底）
    高可靠场景 → with_structured_output() + OutputFixingParser（双保险）
""")

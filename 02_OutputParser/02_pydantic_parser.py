"""
PydanticOutputParser — 用 Pydantic 模型定义结构化输出
模型按定义好的 Schema 输出 JSON，自动校验和解析
"""
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. 定义输出结构 ───
class Book(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")
    summary: str = Field(description="内容简介，50字以内")

parser = PydanticOutputParser(pydantic_object=Book)

# ─── 2. 让模型按 Schema 输出 ───
print("=" * 60)
print("PydanticOutputParser — 结构化输出")
print("=" * 60)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一名图书管理员。\n{format_instructions}"),
    ("human", "推荐一本编程书，书名包含{topic}"),
])

chain = prompt | model | parser

result = chain.invoke({
    "topic": "Python",
    "format_instructions": parser.get_format_instructions(),
})

print(f"类型: {type(result).__name__} → Book(BaseModel)")
print(f"  title:   {result.title}")
print(f"  author:  {result.author}")
print(f"  year:    {result.year}")
print(f"  summary: {result.summary}\n")

# ─── 3. 嵌套结构 ───
class Rating(BaseModel):
    score: float = Field(description="评分，满分10")
    count: int = Field(description="评价人数")

class BookDetail(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    rating: Rating = Field(description="评分信息")
    tags: list[str] = Field(description="标签列表")

print("=" * 60)
print("嵌套结构示例")
print("=" * 60)

parser2 = PydanticOutputParser(pydantic_object=BookDetail)
prompt2 = ChatPromptTemplate.from_messages([
    ("system", "按格式输出。\n{format_instructions}"),
    ("human", "推荐一本{topic}相关的书"),
])

chain2 = prompt2 | model | parser2
result2 = chain2.invoke({
    "topic": "Python",
    "format_instructions": parser2.get_format_instructions(),
})

print(f"  title:  {result2.title}")
print(f"  author: {result2.author}")
print(f"  评分:    {result2.rating.score}/10 ({result2.rating.count}人评价)")
print(f"  标签:    {result2.tags}\n")

# ─── 4. 看看 format_instructions 长什么样 ───
print("=" * 60)
print("format_instructions 实际内容")
print("=" * 60)
print(parser.get_format_instructions())

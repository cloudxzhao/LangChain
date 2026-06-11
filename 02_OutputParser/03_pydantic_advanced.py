"""
PydanticOutputParser 进阶用法：复杂嵌套 + 列表 + 校验 + 错误处理
"""
from typing import Optional, Literal
from enum import Enum
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 1. 复杂嵌套结构 ───
class Review(BaseModel):
    score: float = Field(description="评分，满分10")
    comment: str = Field(description="简短评价")

class Chapter(BaseModel):
    title: str = Field(description="章节标题")
    page_count: int = Field(description="页数")

class Book(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")
    tags: list[str] = Field(description="标签，3-5个")
    chapters: list[Chapter] = Field(description="主要章节列表")
    review: Review = Field(description="评分与评价")

print("=" * 60)
print("1. 复杂嵌套：书 → 章节 + 评分")
print("=" * 60)

parser = PydanticOutputParser(pydantic_object=Book)
prompt = ChatPromptTemplate.from_messages([
    ("system", "按 JSON schema 输出。\n{format_instructions}"),
    ("human", "推荐一本{topic}相关的经典书，列出3个主要章节"),
])
chain = prompt | model | parser
book = chain.invoke({
    "topic": "设计模式",
    "format_instructions": parser.get_format_instructions(),
})

print(f"  《{book.title}》 — {book.author} ({book.year})")
print(f"  标签: {book.tags}")
print(f"  评分: {book.review.score}/10 — {book.review.comment}")
print(f"  章节:")
for ch in book.chapters:
    print(f"    - {ch.title} ({ch.page_count}p)")


# ─── 2. List 嵌套 ───
class Person(BaseModel):
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")

class Team(BaseModel):
    team_name: str = Field(description="团队名称")
    members: list[Person] = Field(description="团队成员列表")

print("\n" + "=" * 60)
print("2. 列表嵌套：团队 → 成员列表")
print("=" * 60)

parser2 = PydanticOutputParser(pydantic_object=Team)
prompt2 = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "创建一个{team_type}团队，包含3名成员"),
])
chain2 = prompt2 | model | parser2
team = chain2.invoke({
    "team_type": "AI 研发",
    "format_instructions": parser2.get_format_instructions(),
})

print(f"  团队: {team.team_name}")
for m in team.members:
    print(f"    - {m.name} ({m.age}岁)")


# ─── 3. Optional 字段 + 默认值 ───
class Config(BaseModel):
    host: str = Field(default="localhost", description="主机地址")
    port: int = Field(default=8080, description="端口号")
    debug: bool = Field(default=False, description="是否开启调试")
    description: Optional[str] = Field(default=None, description="可选描述")

print("\n" + "=" * 60)
print("3. Optional + 默认值")
print("=" * 60)

parser3 = PydanticOutputParser(pydantic_object=Config)
prompt3 = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "创建一个{topic}的配置，host=0.0.0.0，port=3000，启用调试"),
])
chain3 = prompt3 | model | parser3
cfg = chain3.invoke({
    "topic": "Web服务",
    "format_instructions": parser3.get_format_instructions(),
})

print(f"  host={cfg.host}, port={cfg.port}, debug={cfg.debug}, desc={cfg.description}")


# ─── 4. Literal 枚举字段 ───
class OrderStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"

class Order(BaseModel):
    order_id: str = Field(description="订单号")
    status: OrderStatus = Field(description="订单状态")
    total: float = Field(description="订单金额")

print("\n" + "=" * 60)
print("4. Literal/Enum — 限定字段取值")
print("=" * 60)

parser4 = PydanticOutputParser(pydantic_object=Order)
prompt4 = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "创建一个{topic}订单，金额199.99"),
])
chain4 = prompt4 | model | parser4
order = chain4.invoke({
    "topic": "笔记本电脑",
    "format_instructions": parser4.get_format_instructions(),
})

print(f"  订单: {order.order_id}")
print(f"  金额: {order.total}")
print(f"  状态: {order.status.value}")


# ─── 5. 字段校验（模型可能输出非法数据）────
class Product(BaseModel):
    name: str = Field(description="商品名")
    price: float = Field(description="价格，单位元")

    @field_validator("price")
    @classmethod
    def price_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"价格必须大于0，收到: {v}")
        return v

print("\n" + "=" * 60)
print("5. 字段校验 — 数据合法性检查")
print("=" * 60)

parser5 = PydanticOutputParser(pydantic_object=Product)
prompt5 = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "推荐一个商品{topic}，定价为{x}元"),
])

try:
    product = (prompt5 | model | parser5).invoke({
        "topic": "机械键盘",
        "x": "599",
        "format_instructions": parser5.get_format_instructions(),
    })
    print(f"  ✓ {product.name}: ¥{product.price}")
except Exception as e:
    print(f"  ✗ 校验失败: {e}")


# ─── 6. 解析失败时如何处理 ───
print("\n" + "=" * 60)
print("6. 错误处理 — 解析失败时捕获")
print("=" * 60)

# 故意给一个不匹配的 Schema 让模型输出困难
class StrictProduct(BaseModel):
    name: str = Field(description="商品名，2-10个汉字")
    price: float = Field(description="价格，必须是整数")
    stock: int = Field(description="库存量，0-999")

parser6 = PydanticOutputParser(pydantic_object=StrictProduct)
prompt6 = ChatPromptTemplate.from_messages([
    ("system", "输出 JSON。\n{format_instructions}"),
    ("human", "推荐一个商品"),
])

try:
    result = (prompt6 | model | parser6).invoke({
        "format_instructions": parser6.get_format_instructions(),
    })
    print(f"  ✓ {result.name}: ¥{result.price} (库存:{result.stock})")
except Exception as e:
    error_msg = str(e)
    print(f"  ✗ 解析失败 (这在实际中偶尔会发生)")
    print(f"  错误: {error_msg[:200]}...")
    print(f"  应对: 重试 / 用 OutputFixingParser 自动修复")

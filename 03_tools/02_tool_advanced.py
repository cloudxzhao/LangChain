"""
Tool 进阶用法：结构化参数 / 并行调用 / 错误处理
"""
import json
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. 工具使用 Pydantic 定义参数 ───
class SearchInput(BaseModel):
    query: str = Field(description="搜索关键词")
    limit: int = Field(default=10, description="返回结果数量，默认10")

@tool(args_schema=SearchInput)
def search_web(query: str, limit: int = 10) -> list[str]:
    """搜索网络信息"""
    print(f"  [搜索] query={query}, limit={limit}")
    return [f"{query} 结果{i+1}" for i in range(limit)]

# 更简洁的方式：直接在函数注解里写
@tool
def search_database(query: str, table: str = "users") -> list[dict]:
    """在数据库中搜索"""
    print(f"  [数据库] query={query}, table={table}")
    return [{"id": 1, "name": f"{query}的结果"}]


# ─── 2. 并行调用多个工具 ───
print("=" * 60)
print("1. 并行调用多个工具")
print("=" * 60)

model_with_tools = model.bind_tools([search_web, search_database])
messages = [HumanMessage(content="搜索 Python 和 Rust 的区别，限制5条结果")]
response = model_with_tools.invoke(messages)
messages.append(response)

print(f"模型调用了 {len(response.tool_calls)} 个工具:")
tools_map = {"search_web": search_web, "search_database": search_database}

for tc in response.tool_calls:
    fn = tools_map[tc["name"]]
    result = fn.invoke(tc["args"])
    print(f"  结果: {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

final = model_with_tools.invoke(messages)
print(f"\n模型回答: {final.content[:200]}...\n")


# ─── 3. 工具出错时处理 ───
print("=" * 60)
print("2. 工具内出错，把错误信息返回给模型")
print("=" * 60)

@tool
def divide(a: float, b: float) -> float:
    """除法运算"""
    if b == 0:
        raise ValueError("除数不能为0")
    return a / b

@tool
def fetch_user(user_id: int) -> dict:
    """根据ID查询用户信息"""
    users = {1: {"name": "张三"}, 2: {"name": "李四"}}
    if user_id not in users:
        return {"error": f"用户 {user_id} 不存在"}
    return users[user_id]

model_with_tools2 = model.bind_tools([divide, fetch_user])
tools_map2 = {"divide": divide, "fetch_user": fetch_user}

messages = [HumanMessage(content="计算 10/0，然后查询用户ID为3的信息")]
response = model_with_tools2.invoke(messages)
messages.append(response)

for tc in response.tool_calls:
    fn = tools_map2[tc["name"]]
    try:
        result = fn.invoke(tc["args"])
    except Exception as e:
        result = f"{type(e).__name__}: {e}"
    print(f"  执行 {tc['name']}({tc['args']}) → {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

final = model_with_tools2.invoke(messages)
print(f"\n模型处理错误后的回答: {final.content}\n")


# ─── 4. 复杂结构化参数 ───
print("=" * 60)
print("3. 复杂结构化参数")
print("=" * 60)

class Address(BaseModel):
    street: str = Field(description="街道")
    city: str = Field(description="城市")
    zipcode: str = Field(description="邮编")

class OrderInput(BaseModel):
    product: str = Field(description="商品名")
    quantity: int = Field(description="数量", ge=1, le=100)
    shipping_address: Address = Field(description="收货地址")

@tool(args_schema=OrderInput)
def create_order(product: str, quantity: int, shipping_address: Address) -> str:
    """创建订单"""
    print(f"  [订单] {product} x{quantity}")
    print(f"  地址: {shipping_address}")
    return f"订单创建成功: {product} x{quantity} 将送到 {shipping_address.city}"

model_with_tools3 = model.bind_tools([create_order])
messages = [HumanMessage(content="帮我下单3本Python书，送到北京朝阳区")]
response = model_with_tools3.invoke(messages)
messages.append(response)

for tc in response.tool_calls:
    print(f"\n工具调用:\n  {json.dumps(tc, ensure_ascii=False, indent=2)}")
    fn = tools_map.get(tc["name"], create_order)
    result = fn.invoke(tc["args"])
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

final = model_with_tools3.invoke(messages)
print(f"\n模型回答: {final.content}")

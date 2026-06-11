"""
Tool 定义与调用基础
"""
import json
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. 定义工具 ───
# 函数名 + 参数类型注解 + 文档字符串 = 自动生成工具 Schema
@tool
def add(a: int, b: int) -> int:
    """将两个数相加"""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """将两个数相乘"""
    return a * b

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气"""
    # 模拟查询
    weather_data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "阵雨，30°C"}
    return weather_data.get(city, f"没有 {city} 的天气数据")

print("工具列表:")
for t in [add, multiply, get_weather]:
    print(f"  {t.name}: {t.description}")
    print(f"    args: {t.args}")
print()


# ─── 2. 模型调用工具 ───
# 关键步骤：用 bind_tools 把工具注册到模型
model_with_tools = model.bind_tools([add, multiply, get_weather])

print("=" * 60)
print("模型调用工具")
print("=" * 60)

response = model_with_tools.invoke([
    HumanMessage(content="计算 123 + 456 等于多少？然后再乘以 2")
])

print(f"模型回复: {response.content}")
print(f"是否调用工具: {bool(response.tool_calls)}")
if response.tool_calls:
    for tc in response.tool_calls:
        print(f"  - 工具: {tc['name']}")
        print(f"    参数: {tc['args']}")
        print(f"    ID:   {tc['id']}")
print()


# ─── 3. 手动执行工具 + 结果返回给模型 ───
print("=" * 60)
print("执行工具并返回结果")
print("=" * 60)

# 工具映射表
tools_map = {"add": add, "multiply": multiply, "get_weather": get_weather}

# 收集所有消息
messages = [HumanMessage(content="北京天气怎么样？同时帮我计算 3 * 7")]
response = model_with_tools.invoke(messages)
messages.append(response)

for tc in response.tool_calls:
    tool_fn = tools_map[tc["name"]]
    result = tool_fn.invoke(tc["args"])
    print(f"  执行 {tc['name']}({tc['args']}) = {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

# 把工具执行结果送回模型
final_response = model_with_tools.invoke(messages)
print(f"\n模型最终回答:")
for m in messages[1:]:
    role = "模型" if m.type == "ai" else "工具结果"
    print(f"  [{role}] {m.content[:80]}")
print(f"  [最终回答] {final_response.content}")

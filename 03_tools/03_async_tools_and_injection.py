"""
Tool 进阶：async 工具 / InjectedToolArg / BaseTool 类方式

三种定义工具的方式对比：
  1. @tool 装饰器（异步版）
  2. StructuredTool.from_function() — 无需装饰器,显式定义
  3. BaseTool 子类 — 完全控制的类方式

以及 InjectedToolArg：让工具"感知"运行上下文
"""
import asyncio
import json
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool, StructuredTool, BaseTool, InjectedToolArg
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0)


# ─── 1. async 工具 ───
print("=" * 60)
print("1. async 工具 — 模拟异步 I/O 操作")
print("=" * 60)


@tool
async def fetch_weather_async(city: str) -> str:
    """异步获取指定城市的天气（模拟 API 调用）"""
    await asyncio.sleep(0.1)  # 模拟网络延迟
    weather_data = {"北京": "晴 25°C", "上海": "多云 28°C", "深圳": "阵雨 30°C"}
    return weather_data.get(city, f"未找到{city}")


@tool
async def search_async(query: str, limit: int = 5) -> str:
    """异步搜索信息"""
    await asyncio.sleep(0.1)
    return f"找到 {limit} 条关于'{query}'的结果"


async def demo_async_tools():
    print("  [测试异步调用]")
    r1 = await fetch_weather_async.ainvoke({"city": "北京"})
    r2 = await search_async.ainvoke({"query": "Python", "limit": 3})
    print(f"    天气: {r1}")
    print(f"    搜索: {r2}")

    async_tools = [fetch_weather_async, search_async]
    model_with_tools = model.bind_tools(async_tools)

    response = await model_with_tools.ainvoke(
        [HumanMessage(content="查北京天气并搜索Python")]
    )
    print(f"    模型决定调用: {[tc['name'] for tc in (response.tool_calls or [])]}")
    print()


asyncio.run(demo_async_tools())


# ─── 2. StructuredTool.from_function() — 不用装饰器 ───
print("=" * 60)
print("2. StructuredTool.from_function() — 普通函数变工具")
print("=" * 60)


class CalculatorInput(BaseModel):
    expression: str = Field(description="数学表达式，如 '2+3*4'")


def calculator(expression: str) -> float:
    """安全计算数学表达式"""
    # 安全起见，只允许数字和运算符
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return f"错误: 表达式包含不允许的字符"
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return float(result)
    except Exception as e:
        return f"计算错误: {e}"


calc_tool = StructuredTool.from_function(
    func=calculator,
    name="calculator",
    description="安全计算数学表达式",
    args_schema=CalculatorInput,
)

print(f"  工具名: {calc_tool.name}")
print(f"  描述: {calc_tool.description}")
print(f"  invoke: calculator(2+3*4) = {calc_tool.invoke({'expression': '2+3*4'})}")
print()


# ─── 3. BaseTool 子类 — 完全控制的类方式 ───
print("=" * 60)
print("3. BaseTool 子类 — 类方式定义工具")
print("=" * 60)


class WordCountInput(BaseModel):
    text: str = Field(description="要统计的文本")
    count_chinese: bool = Field(default=True, description="是否统计中文字数")


class WordCountTool(BaseTool):
    """统计文本字数"""
    name: str = "word_count"
    description: str = "统计文本的字数和字符数"
    args_schema: type[BaseModel] = WordCountInput

    def _run(self, text: str, count_chinese: bool = True) -> str:
        chars = len(text)
        result = f"总字符: {chars}"
        if count_chinese:
            # 粗糙的中文字数统计
            chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
            result += f", 中文字: {chinese_chars}"
        return result


word_count = WordCountTool()
print(f"  工具名: {word_count.name}")
print(f"  类名: {word_count.__class__.__name__}")
print(f"  invoke: {word_count.invoke({'text': 'Python是一门编程语言', 'count_chinese': True})}")
print()


# ─── 4. 工具对比：绑定后测试 ───
print("=" * 60)
print("4. 三种方式绑定后效果完全一致")
print("=" * 60)

all_tools = [calc_tool, word_count]
model_with_tools = model.bind_tools(all_tools)

response = model_with_tools.invoke([
    HumanMessage(content="计算 (10+5)*3，然后统计'人工智能改变了世界'的字数")
])
print(f"  模型调用工具数: {len(response.tool_calls or [])}")
for tc in (response.tool_calls or []):
    fn = calc_tool if tc["name"] == "calculator" else word_count
    result = fn.invoke(tc["args"])
    print(f"    {tc['name']}({tc['args']}) → {result}")
print()


# ─── 5. InjectedToolArg — 让工具感知配置（LangChain 1.x 高级特性）───
print("=" * 60)
print("5. InjectedToolArg — 让工具无需传入就能拿到上下文")
print("=" * 60)

# 注意：InjectedToolArg 主要用于通过 RunnableConfig 注入值
# 这里展示概念：标记为'系统注入'的参数，不暴露给模型

from langchain_core.tools import InjectedToolArg


@tool
def get_user_profile(
    user_id: str,
    caller_name: str = InjectedToolArg(),
) -> str:
    """获取用户信息"""
    return f"用户{user_id}的个人资料（调用者: {caller_name or '系统'}）"


# 看工具 Schema：caller_name 不会暴露给模型
schema = get_user_profile.get_input_schema()
print(f"  工具名: {get_user_profile.name}")
print(f"  输入 Schema 字段: {list(schema.model_fields.keys())}")
# InjectedToolArg 标记的字段不在 args_schema 中向模型暴露
print(f"  注意: caller_name 被标记为 InjectedToolArg，model 看不到此参数")
print(f"        运行时通过 config 注入，适合日志/权限/追踪等横切关注点")
print()


# ─── 6. 对比总结 ───
print("=" * 60)
print("6. 工具定义方式对比")
print("=" * 60)
print("""
  ┌──────────────────────────┬──────────┬──────────┬────────────────────────┐
  │ 方式                      │ 代码量    │ 灵活性    │ 适用场景                 │
  ├──────────────────────────┼──────────┼──────────┼────────────────────────┤
  │ @tool 装饰器              │ 最少      │ 中       │ 快速开发，函数即工具       │
  │ StructuredTool.from_func  │ 少       │ 高       │ 已有函数想转工具           │
  │ BaseTool 子类             │ 多       │ 最高      │ 复杂逻辑、状态管理、复用   │
  │ @tool + async def         │ 最少      │ 中       │ 需要异步 I/O 的工具        │
  │ @tool + InjectedToolArg   │ 最少      │ 中       │ 需要运行时配置注入         │
  └──────────────────────────┴──────────┴──────────┴────────────────────────┘

  建议：
    - 起始用 @tool → 快速验证想法
    - 复用已有函数 → StructuredTool.from_function()
    - 需要状态/复杂生命周期 → BaseTool 子类
    - 异步 I/O → async @tool
""")

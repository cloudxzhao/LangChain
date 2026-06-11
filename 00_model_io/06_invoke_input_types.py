"""
invoke() 可接受的输入类型汇总
LanguageModelInput = str | PromptValue | Sequence[MessageLikeRepresentation]

MessageLikeRepresentation = BaseMessage | tuple[str, str] | list[str] | str | dict
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompt_values import StringPromptValue, ChatPromptValue
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. str — 最简单，直接传字符串 ───
print("=" * 60)
print("1. str — 直接传字符串")
print("=" * 60)
r = model.invoke("用一句话介绍 Python")
print(f"  输入: str\n  输出: {r.content}\n")

# ─── 2. Sequence[BaseMessage] — 消息对象列表 ───
print("=" * 60)
print("2. Sequence[BaseMessage] — 消息对象列表（最常用）")
print("=" * 60)
r = model.invoke([HumanMessage(content="用一句话介绍 Python")])
print(f"  输入: [HumanMessage]\n  输出: {r.content}\n")

# ─── 3. tuple[str, str] — (消息类型, 内容) ───
print("=" * 60)
print("3. Sequence[tuple] — (类型, 内容) 元组列表")
print("=" * 60)
r = model.invoke([
    ("system", "你只用一句话回答"),
    ("human", "用一句话介绍 Python"),
])
print(f"  输入: [('system', '...'), ('human', '...')]\n  输出: {r.content}\n")

# ─── 4. 混合 BaseMessage + tuple ───
print("=" * 60)
print("4. 混合：BaseMessage + tuple 混用")
print("=" * 60)
r = model.invoke([
    SystemMessage(content="你只用5个字以内的简洁风格回答"),
    ("human", "用一句话介绍 Python"),
])
print(f"  输入: [SystemMessage, ('human', '...')]\n  输出: {r.content}\n")

# ─── 5. dict — 字典形式 ───
print("=" * 60)
print("5. Sequence[dict] — 字典形式")
print("=" * 60)
r = model.invoke([
    {"type": "system", "content": "你只用一句话回答"},
    {"type": "human", "content": "用一句话介绍 Python"},
])
r2 = model.invoke([
    {"role": "system", "content": "你只用一句话回答"},
    {"role": "human", "content": "用一句话介绍 Python"},
])
print(f"  输入: [{{'type':'system',...}}, {{'type':'human',...}}]\n  输出: {r.content}\n")
print(f"  输入: [{{'role':'system',...}}, {{'role':'human',...}}]\n  输出: {r2.content}\n")
"""
LangChain 源码里 dict 格式的处理逻辑
  try:
      msg_type = msg_kwargs.pop("role")   # 先尝试 role
  except KeyError:
      msg_type = msg_kwargs.pop("type")   # 再尝试 type
"""

# ─── 6. PromptValue — 由 PromptTemplate 产生的值 ───
print("=" * 60)
print("6. PromptValue — 模板渲染后的值")
print("=" * 60)
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，回答不超过15个字"),
    ("human", "{input}"),
])
prompt_value = prompt.invoke({"role": "Python专家", "input": "介绍Python"})
print(f"  PromptValue 类型: {type(prompt_value).__name__}")
r = model.invoke(prompt_value)
print(f"  输出: {r.content}\n")

# ─── 7. 验证：字符串和 ["msg1", "msg2"] 列表 ───
print("=" * 60)
print("7. Sequence[str] — 字符串列表")
print("=" * 60)
r = model.invoke(["你好", "请介绍Python"])  # 注意：多条消息，模型按顺序看到
print(f"  输入: ['你好', '请介绍Python']\n  输出: {r.content}\n")

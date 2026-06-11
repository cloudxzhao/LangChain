"""
ChatPromptTemplate 核心用法
"""
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. from_messages — 最常用，用 (role, 模板) 元组定义 ───
print("=" * 60)
print("1. from_messages — 多消息模板")
print("=" * 60)

# 对话类
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，回答不超过20个字"),
    ("human", "{input}"),
])
print(f"  输入变量: {prompt.input_variables}")
value = prompt.invoke({"role": "历史老师dui", "input": "介绍一下秦始皇"})
print(f"  渲染后的消息数: {len(value.to_messages())}")
print(f"  system: {value.to_messages()[0].content}")
print(f"  human:  {value.to_messages()[1].content}\n")

# 直接 chain 调用
chain = prompt | model
r = chain.invoke({"role": "历史老师", "input": "介绍一下秦始皇"})
print(f"  chain 输出: {r.content}\n")

# ─── 2. PromptTemplate — 单字符串模板（非对话场景） ───
print("=" * 60)
print("2. PromptTemplate — 单字符串模板")
print("=" * 60)

single = PromptTemplate.from_template("翻译成{target_lang}: {text}")
print(f"  输入变量: {single.input_variables}")
print(f"  渲染后: {single.invoke({'target_lang': '英文', 'text': '你好'})}\n")

# ─── 3. MessagesPlaceholder — 为历史消息留位置 ───
print("=" * 60)
print("3. MessagesPlaceholder — 历史消息占位")
print("=" * 60)

prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的助手"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

history = [HumanMessage(content="我叫小明"), AIMessage(content="你好小明！")]
value = prompt_with_history.invoke({"history": history, "input": "我叫什么名字？"})
for i, m in enumerate(value.to_messages()):
    print(f"  [{i}] {m.type}: {m.content}")
print()

# 带历史消息的 chain
chain_with_history = prompt_with_history | model
r = chain_with_history.invoke({"history": history, "input": "我叫什么名字？"})
print(f"  chain 输出: {r.content}\n")

# ─── 4. 部分变量（partial）————
print("=" * 60)
print("4. partial — 预设部分变量")
print("=" * 60)

prompt_partial = ChatPromptTemplate.from_messages([
    ("system", "你用{style}风格回答"),
    ("human", "{input}"),
]).partial(style="诗意的")
r = model.invoke(prompt_partial.invoke({"input": "介绍Python"}))
print(f"  诗意风格: {r.content}\n")

prompt_partial2 = ChatPromptTemplate.from_messages([
    ("system", "你用{style}风格回答"),
    ("human", "{input}"),
]).partial(style="极简的")
r = model.invoke(prompt_partial2.invoke({"input": "介绍Python"}))
print(f"  极简风格: {r.content}\n")

"""
Few-Shot Prompting：给模型几个示例，让它按示例格式回答

三种方式：
  1. 手动拼接示例到 prompt
  2. FewShotChatMessagePromptTemplate — 最常用
  3. 基于语义相似度的动态示例选择（SemanticSimilarityExampleSelector）
"""
from dotenv import load_dotenv
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    PromptTemplate,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 1. 手动 few-shot：直接把示例写在 prompt 里 ───
print("=" * 60)
print("1. 手动 few-shot — 直接写在系统提示中")
print("=" * 60)

manual_fewshot = ChatPromptTemplate.from_messages([
    ("system", """你是一个翻译助手。翻译规则：
中文动物名 → 英文 + emoji + 一句趣味知识

示例：
  猫 → 🐱 Cat — Cats sleep 16 hours a day!
  狗 → 🐶 Dog — Dogs can smell 1000x better than humans!
  熊猫 → 🐼 Panda — Pandas eat 12kg of bamboo daily!

请按同样格式翻译用户输入的动物名。"""),
    ("human", "{animal}"),
])

chain = manual_fewshot | model
r = chain.invoke({"animal": "企鹅"})
print(f"  输入: 企鹅")
print(f"  输出: {r.content}\n")


# ─── 2. FewShotChatMessagePromptTemplate — 结构化 few-shot ───
print("=" * 60)
print("2. FewShotChatMessagePromptTemplate — 结构化示例管理")
print("=" * 60)

# 定义示例
examples = [
    {"input": "你好", "output": "Hello"},
    {"input": "再见", "output": "Goodbye"},
    {"input": "谢谢", "output": "Thank you"},
    {"input": "对不起", "output": "I'm sorry"},
]

# 把每个示例转成 human/ai 消息对
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

fewshot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 组装完整 prompt：系统提示 + 示例 + 用户输入
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是中英翻译助手，直接输出英文译文，不要解释。"),
    fewshot_prompt,
    ("human", "{input}"),
])

chain2 = final_prompt | model
r = chain2.invoke({"input": "很高兴认识你"})
print(f"  示例数: {len(examples)} 个")
print(f"  输入: 很高兴认识你")
print(f"  输出: {r.content}")

# 看看完整 prompt 长什么样
print(f"\n  完整 prompt 结构:")
for i, m in enumerate(final_prompt.invoke({"input": "很高兴认识你"}).to_messages()):
    print(f"    [{i}] {m.type:6s}: {str(m.content)[:60]}...")
print()


# ─── 3. 情感分析 few-shot — 控制输出格式 ───
print("=" * 60)
print("3. 情感分析 few-shot — 让模型输出固定格式")
print("=" * 60)

sentiment_examples = [
    {"text": "这个产品太好了，物超所值！", "answer": "情感: 正面 | 理由: 使用正向评价词'太好''物超所值'"},
    {"text": "发货太慢了，包装也破损了。", "answer": "情感: 负面 | 理由: 投诉物流和包装问题"},
    {"text": "产品还行，不好不坏。", "answer": "情感: 中性 | 理由: 使用中性词'还行'，无强烈倾向"},
]

sentiment_example_prompt = ChatPromptTemplate.from_messages([
    ("human", "分析情感：{text}"),
    ("ai", "{answer}"),
])

sentiment_fewshot = FewShotChatMessagePromptTemplate(
    example_prompt=sentiment_example_prompt,
    examples=sentiment_examples,
)

sentiment_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "你是一个情感分析专家。按示例格式直接输出，不要加其他文字。"),
        sentiment_fewshot,
        ("human", "分析情感：{text}"),
    ])
    | model
)

r = sentiment_chain.invoke({"text": "客服态度很好，但等了半小时才接通。"})
print(f"  输入: 客服态度很好，但等了半小时才接通。")
print(f"  输出: {r.content}\n")


# ─── 4. 对比：无 few-shot vs 有 few-shot ───
print("=" * 60)
print("4. 对比：无 few-shot vs 有 few-shot")
print("=" * 60)

# 无示例的 prompt
no_fewshot = ChatPromptTemplate.from_messages([
    ("system", "你是中英翻译助手。"),
    ("human", "{input}"),
]) | model

# 有示例的 prompt（上面定义好的 chain2）
test_inputs = [
    "我不知道该怎么办",
    "请等一下",
    "祝你好运",
]

for inp in test_inputs:
    r_no = no_fewshot.invoke({"input": inp})
    r_with = chain2.invoke({"input": inp})
    print(f"  输入: {inp}")
    print(f"    无 few-shot: {r_no.content}")
    print(f"    有 few-shot: {r_with.content}")
    print()

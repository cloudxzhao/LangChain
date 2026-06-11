"""
LCEL (LangChain Expression Language) 核心用法
"""
import json
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch,
)
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. 基础 Pipe — 你已经见过的 ───
print("=" * 60)
print("1. 基础 pipe: prompt | model | parser")
print("=" * 60)

chain = ChatPromptTemplate.from_messages([
    ("human", "用一句话介绍{topic}"),
]) | model | StrOutputParser()

print(f"  结果: {chain.invoke({'topic': 'LCEL'})}\n")


# ─── 2. RunnablePassthrough — 透传 ───
print("=" * 60)
print("2. RunnablePassthrough: 原样传递数据")
print("=" * 60)

# 不做事，直接把输入传出去
result = RunnablePassthrough().invoke({"a": 1, "b": 2})
print(f"  透传: {result}\n")


# ─── 3. .assign() — 在 dict 中添加新字段 ───
print("=" * 60)
print("3. .assign(): 保留原字段，添加新字段")
print("=" * 60)

chain = (
    RunnablePassthrough.assign(
        greeting=lambda x: f"你好，请介绍{x['topic']}",
    )
    | ChatPromptTemplate.from_messages([("human", "{greeting}")])
    | model
    | StrOutputParser()
)
print(f"  结果: {chain.invoke({'topic': 'Python'})}\n")

# 更实用的例子：先生成回答，再翻译
translate_prompt = ChatPromptTemplate.from_messages([("human", "把以下内容翻译成英文:\n{output}")])
chain2 = (
    RunnablePassthrough.assign(
        output=ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")]) | model | StrOutputParser()
    )
    | translate_prompt
    | model
    | StrOutputParser()
)
print(f"  [先介绍再翻译]: {chain2.invoke({'topic': 'Python'})}\n")


# ─── 4. RunnableParallel — 并行执行多条链 ───
print("=" * 60)
print("4. RunnableParallel: 并行执行")
print("=" * 60)

write_story = (
    ChatPromptTemplate.from_messages([("human", "用30字以内写一个关于{topic}的短故事")])
    | model | StrOutputParser()
)
write_poem = (
    ChatPromptTemplate.from_messages([("human", "用20字以内写一首关于{topic}的诗")])
    | model | StrOutputParser()
)

parallel_chain = RunnableParallel(story=write_story, poem=write_poem)
result = parallel_chain.invoke({"topic": "大海"})
print(f"  故事: {result['story']}")
print(f"  诗:   {result['poem']}\n")


# ─── 5. RunnableLambda — 用普通函数做节点 ───
print("=" * 60)
print("5. RunnableLambda: 函数即节点")
print("=" * 60)

def count_words(text: str) -> dict:
    """统计文本字数"""
    return {"text": text, "word_count": len(text)}

chain = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | model
    | StrOutputParser()
    | RunnableLambda(count_words)
)
result = chain.invoke({"topic": "Python"})
print(f"  文本: {result['text']}")
print(f"  字数: {result['word_count']}\n")


# ─── 6. 链的拆解：不直接用 | 也能组合 ───
print("=" * 60)
print("6. 链的拆解：.pipe() 等价于 |")
print("=" * 60)

# 这两种写法等价
chain_pipe = RunnablePassthrough().pipe(
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")]),
    model,
    StrOutputParser(),
)
chain_or = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | model
    | StrOutputParser()
)
print(f"  .pipe(): {chain_pipe.invoke({'topic': 'Python'})}")
print(f"  |:       {chain_or.invoke({'topic': 'Python'})}\n")

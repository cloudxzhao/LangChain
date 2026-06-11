"""
LCEL 生产级特性：Config 传递 / with_fallbacks / with_retry / 生命周期监听

这些是 LangChain 1.x 中 LCEL 面向生产环境的重要特性：
  1. RunnableConfig — 给链传递 metadata / tags / callbacks
  2. with_fallbacks — 主模型出错时自动切换备选
  3. with_retry — 自动重试（网络抖动等临时错误）
  4. with_listeners — 监听链生命周期
  5. @chain 装饰器 — LangChain 1.x 推荐的链定义方式
"""
import time
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda,
    RunnableConfig,
    chain,
)
from langchain_core.runnables.utils import InputType, OutputType
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)


# ─── 1. RunnableConfig — 传递 metadata / tags ───
print("=" * 60)
print("1. RunnableConfig — 给链传递 metadata / tags")
print("=" * 60)

chain = (
    ChatPromptTemplate.from_messages([("human", "用5个字介绍{topic}")])
    | model
    | StrOutputParser()
)

# 通过 config 传递 metadata/tags/runtime 信息
result = chain.invoke(
    {"topic": "Python"},
    config=RunnableConfig(
        tags=["demo", "production-feature"],
        metadata={"user_id": "123", "session_id": "abc-456"},
        run_name="intro_chain",
    ),
)
print(f"  结果: {result}")
print(f"  tags 和 metadata 会被写入 LangSmith 追踪，方便过滤和调试")
print()


# ─── 2. with_fallbacks — 主模型挂了自动切备选 ───
print("=" * 60)
print("2. with_fallbacks — 主模型出错，自动切换到备选模型")
print("=" * 60)

# 模拟一个会出错的链（需要 fallback）
primary_chain = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | model
    | StrOutputParser()
)

# 备选模型：用 ChatOpenAI（如果有的话），或另一个 DeepSeek 实例
backup_model = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.3,
    # 如果 openai key 没配，用这个演示概念
)
fallback_model = ChatDeepSeek(model="deepseek-chat", temperature=0.5)

# 把两个模型链做成主备
main_chain = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | model
    | StrOutputParser()
)

backup_chain = (
    ChatPromptTemplate.from_messages([("human", "用一句话介绍{topic}")])
    | fallback_model
    | StrOutputParser()
)

# with_fallbacks: 主链正常就用主链，主链抛异常就切备链
robust_chain = main_chain.with_fallbacks([backup_chain])

print(f"  正常调用 → {robust_chain.invoke({'topic': 'Python'})}")
print(f"  如果主模型宕机，with_fallbacks 自动切换到 fallback_chain")
print()


# ─── 3. with_retry — 自动重试 ───
print("=" * 60)
print("3. with_retry — 调用失败时自动重试")
print("=" * 60)

# 模拟一个偶尔失败的操作
call_count = {"count": 0}

def maybe_fail(text: str) -> str:
    """前 2 次调用失败，第 3 次成功"""
    call_count["count"] += 1
    if call_count["count"] < 3:
        raise RuntimeError(f"第{call_count['count']}次模拟网络故障")
    return f"[第{call_count['count']}次成功] {text}"

flaky_node = RunnableLambda(maybe_fail)

# .with_retry(): 最多重试 3 次，指数退避等待
robust_node = flaky_node.with_retry(
    stop_after_attempt=3,
    wait_exponential_multiplier=100,  # 100ms → 200ms → 400ms
)

print("  调用模拟故障节点（前2次失败，第3次应成功）...")
start = time.time()
try:
    result = robust_node.invoke("Hello")
    elapsed = (time.time() - start) * 1000
    print(f"  ✓ 成功: {result}")
    print(f"  耗时: {elapsed:.0f}ms (含 2 次重试等待)")
except Exception as e:
    print(f"  ✗ 3次都失败: {e}")
print()


# ─── 4. with_listeners — 生命周期监听 ───
print("=" * 60)
print("4. with_listeners — 监听链的 on_start / on_end / on_error")
print("=" * 60)

chain_simple = (
    ChatPromptTemplate.from_messages([("human", "用3个字介绍{topic}")])
    | model
    | StrOutputParser()
)

def on_start(run_obj):
    print(f"  ▶ [开始] run_type={run_obj.get('type', '')}, name={run_obj.get('name', '')}")

def on_end(response):
    output = response.get("output", "")
    if isinstance(output, str):
        print(f"  ■ [结束] output={output!r}")

def on_error(error):
    print(f"  ✗ [错误] {error}")

observed_chain = chain_simple.with_listeners(
    on_start=on_start,
    on_end=on_end,
    on_error=on_error,
)

result = observed_chain.invoke({"topic": "Python"})
print()


# ─── 5. @chain 装饰器 — 自定义链的定义方式 ───
print("=" * 60)
print("5. @chain 装饰器 — LangChain 1.x 推荐的自定义链方式")
print("=" * 60)


@chain
def story_chain(inputs: dict) -> str:
    """自定义链：接收 topic 和 style，生成故事 + 翻译"""
    topic = inputs["topic"]
    style = inputs.get("style", "简洁")

    # 步骤 1: 生成故事
    gen_prompt = ChatPromptTemplate.from_messages([
        ("human", f"用{{style}}风格写一个关于{{topic}}的20字短故事")
    ])
    gen_chain = gen_prompt | model | StrOutputParser()
    story = gen_chain.invoke({"topic": topic, "style": style})

    # 步骤 2: 翻译成英文
    trans_prompt = ChatPromptTemplate.from_messages([
        ("human", "把以下内容翻译成英文:\n{text}")
    ])
    trans_chain = trans_prompt | model | StrOutputParser()
    translation = trans_chain.invoke({"text": story})

    return {"story_cn": story, "story_en": translation}


result = story_chain.invoke({"topic": "程序员", "style": "幽默"})
print(f"  中文: {result['story_cn']}")
print(f"  英文: {result['story_en']}")
print()


# ─── 6. @chain + stream 兼容 ───
print("=" * 60)
print("6. @chain 装饰器也支持 .stream() / .batch() / .with_fallbacks()")
print("=" * 60)

# @chain 生成的是 Runnable，享有完整的 Runnable 接口
print(f"  story_chain 类型: {type(story_chain).__name__}")
print(f"  支持 .invoke(): {hasattr(story_chain, 'invoke')}")
print(f"  支持 .batch():  {hasattr(story_chain, 'batch')}")
print(f"  支持 .with_retry(): {hasattr(story_chain, 'with_retry')}")
print(f"  支持 .with_fallbacks(): {hasattr(story_chain, 'with_fallbacks')}")
print()


# ─── 7. 对比总结 ───
print("=" * 60)
print("7. 生产级 LCEL 特性总结")
print("=" * 60)
print("""
  ┌──────────────────────┬──────────────────────────────────────┐
  │ 特性                  │ 作用                                  │
  ├──────────────────────┼──────────────────────────────────────┤
  │ RunnableConfig       │ 传递 tags/metadata/run_name 到追踪系统 │
  │ .with_fallbacks()    │ 主链故障自动切换备链，保证可用性         │
  │ .with_retry()        │ 网络抖动/临时错误自动重试               │
  │ .with_listeners()    │ 监控链生命周期，集成告警/日志           │
  │ @chain 装饰器         │ 写自定义链的推荐方式，支持完整 Runnable  │
  └──────────────────────┴──────────────────────────────────────┘

  建议组合：
    - 生产链 = base_chain.with_fallbacks(...).with_retry(...).with_listeners(...)
    - 关键路径加 @chain 确保可追踪
""")

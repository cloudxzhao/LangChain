"""
RAG 进阶检索策略：MMR / 多查询 / 上下文压缩 / 自查询 / Ensemble

这些是提升 RAG 质量的关键技巧：
  1. MMR — 最大边际相关性，结果多样化，避免冗余
  2. MultiQueryRetriever — 从多角度生成查询，合并结果
  3. ContextualCompression — 用 LLM 过滤无关内容
  4. SelfQueryRetriever — 按 metadata 过滤 + 语义搜索
  5. EnsembleRetriever — 融合多个检索器结果
"""
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

from embeddings_local import LocalBertEmbeddings

model = ChatDeepSeek(model="deepseek-chat", temperature=0)
embeddings = LocalBertEmbeddings()

# ─── 准备知识库 ───
docs = [
    Document(page_content="Python 是 Guido van Rossum 1991年创建的解释型语言，用于数据科学、Web开发。",
             metadata={"category": "python", "difficulty": "beginner"}),
    Document(page_content="Python 的列表推导式可以一行代码生成列表：[x*2 for x in range(10)]。",
             metadata={"category": "python", "difficulty": "intermediate"}),
    Document(page_content="Python GIL 限制同一时刻只有单线程执行 Python 字节码，IO密集型可用多线程。",
             metadata={"category": "python", "difficulty": "advanced"}),
    Document(page_content="Python 使用 asyncio 实现协程，await 等待异步操作完成，可实现高并发 IO。",
             metadata={"category": "python", "difficulty": "advanced"}),
    Document(page_content="Rust 的所有权系统在编译时保证内存安全，无需垃圾回收，每个值有且仅有一个所有者。",
             metadata={"category": "rust", "difficulty": "intermediate"}),
    Document(page_content="Rust 的借用规则：同一时间可有多个不可变引用，或一个可变引用，但不能同时。",
             metadata={"category": "rust", "difficulty": "advanced"}),
    Document(page_content="Rust 的 cargo 是包管理和构建工具，类似 Python 的 pip + virtualenv 组合。",
             metadata={"category": "rust", "difficulty": "beginner"}),
    Document(page_content="Java 由 Sun Microsystems 1995 发布，JVM 让一次编写到处运行成为可能。",
             metadata={"category": "java", "difficulty": "beginner"}),
    Document(page_content="Java 的 Spring Boot 框架简化了企业级应用开发，提供自动配置和依赖注入。",
             metadata={"category": "java", "difficulty": "intermediate"}),
    Document(page_content="LangChain 是 LLM 应用框架，RAG 是检索增强生成的缩写，核心是检索+生成。",
             metadata={"category": "llm", "difficulty": "beginner"}),
]

vectorstore = Chroma.from_documents(docs, embeddings, collection_name="adv_retrieval")
print(f"向量库: {vectorstore._chroma_collection.count()} 个文档\n")


# ════════════════════════════════════════════════════════
# 1. MMR — 最大边际相关性检索（结果多样化）
# ════════════════════════════════════════════════════════
print("=" * 60)
print("1. MMR — 最大边际相关性（结果去冗余）")
print("=" * 60)

query = "Python 的高级特性"

# 普通相似度搜索：可能返回多条高度相似的结果
plain_results = vectorstore.similarity_search(query, k=3)
print(f"  [普通搜索] 查询: {query}")
for i, d in enumerate(plain_results):
    print(f"    [{i+1}] [{d.metadata['category']}] {d.page_content[:60]}...")

# MMR 搜索：平衡相似度与多样性
mmr_results = vectorstore.max_marginal_relevance_search(
    query, k=3, fetch_k=6, lambda_mult=0.5,
)
print(f"\n  [MMR 搜索] lambda_mult=0.5 (相似度与多样性并重)")
for i, d in enumerate(mmr_results):
    print(f"    [{i+1}] [{d.metadata['category']}] {d.page_content[:60]}...")

# lambda_mult=0: 最大化多样性
mmr_diverse = vectorstore.max_marginal_relevance_search(
    query, k=3, fetch_k=6, lambda_mult=0.0,
)
print(f"\n  [MMR 搜索] lambda_mult=0.0 (纯多样性)")
for i, d in enumerate(mmr_diverse):
    print(f"    [{i+1}] [{d.metadata['category']}] {d.page_content[:60]}...")
print()


# ════════════════════════════════════════════════════════
# 2. MultiQueryRetriever — 多角度查询
# ════════════════════════════════════════════════════════
print("=" * 60)
print("2. MultiQueryRetriever — 从多个角度检索")
print("=" * 60)

from langchain.retrievers.multi_query import MultiQueryRetriever

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# MultiQueryRetriever 用 LLM 从不同角度重新表述查询
multi_retriever = MultiQueryRetriever.from_llm(
    llm=model,
    retriever=retriever,
)

query = "Python 如何处理并发问题？"
print(f"  原始查询: {query}")

# 查看生成的多个查询（底层会自动调用 LLM 生成变体）
results = multi_retriever.invoke(query)
print(f"  合并结果: {len(results)} 条")
for i, d in enumerate(results):
    print(f"    [{i+1}] [{d.metadata['category']}] {d.page_content[:60]}...")
print()


# ════════════════════════════════════════════════════════
# 3. ContextualCompression — LLM 压缩无关内容
# ════════════════════════════════════════════════════════
print("=" * 60)
print("3. ContextualCompression — LLM 过滤检索结果中的无关内容")
print("=" * 60)

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainFilter

# LLMChainFilter: 让 LLM 判断每篇文档是否与问题相关
compressor = LLMChainFilter.from_llm(model)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever,
)

query = "Rust 的内存管理特点"
retrieved = retriever.invoke(query)
print(f"  查询: {query}")
print(f"  检索到: {len(retrieved)} 篇（含不太相关的）")

compressed = compression_retriever.invoke(query)
print(f"  压缩后: {len(compressed)} 篇（LLM 过滤掉不相关的）")
for i, d in enumerate(compressed):
    print(f"    [{i+1}] {d.page_content[:60]}...")
print()


# ════════════════════════════════════════════════════════
# 4. SelfQueryRetriever — 语义 + metadata 过滤
# ════════════════════════════════════════════════════════
print("=" * 60)
print("4. SelfQueryRetriever — 语义搜索 + 自动 metadata 过滤")
print("=" * 60)

from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever

# 定义 metadata 字段描述（告诉 LLM 有哪些过滤字段）
metadata_field_info = [
    AttributeInfo(
        name="category",
        description="文档分类：python / rust / java / llm",
        type="string",
    ),
    AttributeInfo(
        name="difficulty",
        description="难度等级：beginner / intermediate / advanced",
        type="string",
    ),
]

document_content_description = "编程语言和框架的文档"

self_query_retriever = SelfQueryRetriever.from_llm(
    llm=model,
    vectorstore=vectorstore,
    document_contents=document_content_description,
    metadata_field_info=metadata_field_info,
)

# 查询时会自动提取 metadata 过滤条件
query = "找 Python 入门级的内容"
results = self_query_retriever.invoke(query)
print(f"  查询: {query}")
print(f"  (LLM 自动识别: category='python', difficulty='beginner')")
for i, d in enumerate(results):
    print(f"    [{i+1}] [{d.metadata['category']}/{d.metadata['difficulty']}] {d.page_content[:50]}...")
print()


# ════════════════════════════════════════════════════════
# 5. 对比总结
# ════════════════════════════════════════════════════════
print("=" * 60)
print("5. 高级检索策略对比")
print("=" * 60)
print("""
  ┌──────────────────────────┬─────────────────────┬────────────────────────────┐
  │ 策略                      │ 核心思想              │ 适用场景                     │
  ├──────────────────────────┼─────────────────────┼────────────────────────────┤
  │ MMR                       │ 平衡相似度与多样性    │ 避免返回高度重复的结果         │
  │ MultiQueryRetriever       │ 多角度生成查询        │ 用户问题表述不完整             │
  │ ContextualCompression     │ LLM 过滤不相关内容    │ 检索结果含噪音                │
  │ SelfQueryRetriever        │ 语义 + metadata 过滤  │ 需要精确筛选（如时间、分类）     │
  │ EnsembleRetriever         │ 融合多个检索器        │ 需要联合关键词+语义搜索         │
  └──────────────────────────┴─────────────────────┴────────────────────────────┘

  典型组合：
    base_retriever → MultiQueryRetriever → ContextualCompression → Top-K 结果 → LLM 生成
""")

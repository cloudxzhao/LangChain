"""
RAG 第二步：Embedding + 向量存储 + 检索
"""
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

load_dotenv("../.env")

# ─── 1. 准备文档 ───
docs = [
    Document(page_content="Python 是 Guido van Rossum 在 1991 年创建的编程语言，以简洁著称。"),
    Document(page_content="Python 广泛应用于数据科学、Web开发、自动化和人工智能。"),
    Document(page_content="Python 的列表推导式是一种简洁的创建列表的语法糖。"),
    Document(page_content="Python 的 GIL（全局解释器锁）限制了多线程的并行执行。"),
    Document(page_content="Java 是由 Sun Microsystems 在 1995 年发布的面向对象编程语言。"),
    Document(page_content="Java 的核心理念是「一次编写，到处运行」（WORA）。"),
    Document(page_content="Java 有强大的垃圾回收机制，自动管理内存。"),
    Document(page_content="Rust 是 Mozilla 开发的系统编程语言，注重安全和并发。"),
    Document(page_content="Rust 的所有权系统在编译时保证内存安全，无需垃圾回收。"),
    Document(page_content="Rust 的 cargo 是强大的包管理和构建工具。"),
]

# ─── 2. 创建向量存储 ───
# 使用 HuggingFace 本地 embedding 模型
from langchain_openai import OpenAIEmbeddings

print("=" * 60)
print("创建向量存储...")
print("=" * 60)

from embeddings_local import LocalBertEmbeddings
embeddings = LocalBertEmbeddings()

# 创建 Chroma 向量库
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="langchain_demo",
)

print(f"  已存入 {vectorstore._chroma_collection.count()} 个文档向量\n")


# ─── 3. 语义检索 ───
print("=" * 60)
print("1. 语义相似度搜索")
print("=" * 60)

query = "哪种语言适合数据科学？"
results = vectorstore.similarity_search(query, k=3)

print(f"  查询: {query}\n")
for i, doc in enumerate(results):
    print(f"  结果[{i+1}]: {doc.page_content}")
print()

# ─── 4. 带分数检索（看到相似度得分）───
print("=" * 60)
print("2. 带相似度分数的搜索")
print("=" * 60)

results = vectorstore.similarity_search_with_score("内存管理", k=3)
for i, (doc, score) in enumerate(results):
    print(f"  结果[{i+1}] (score={score:.4f}): {doc.page_content}")
print()

# ─── 5. 创建检索器（Retriever）— RAG 的关键 ───
print("=" * 60)
print("3. 创建 Retriever")
print("=" * 60)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 检索器可以直接 invoke
retrieved = retriever.invoke("Java 的特点")
print(f"  查询: Java 的特点\n")
for i, doc in enumerate(retrieved):
    print(f"  结果[{i+1}]: {doc.page_content}")
print()


# ─── 6. 查看 embedding 向量长什么样 ───
print("=" * 60)
print("4. Embedding 向量")
print("=" * 60)

vector = embeddings.embed_query("Hello")
print(f"  维度: {len(vector)}")
print(f"  前5个值: {vector[:5]}")
print(f"  向量本身无法阅读，但语义相近的文本在向量空间中距离更近")

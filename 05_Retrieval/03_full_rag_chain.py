"""
RAG 第三步：完整 RAG 链 — 检索 + 生成
"""
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_deepseek import ChatDeepSeek
from embeddings_local import LocalBertEmbeddings

load_dotenv("../.env")

# ─── 1. 准备知识库 ───
knowledge_docs = [
    Document(page_content="Python 由 Guido van Rossum 于 1991 年发布，是一门解释型高级编程语言。"),
    Document(page_content="Python 的设计哲学强调代码可读性，使用缩进而不是花括号来组织代码块。"),
    Document(page_content="Python 是动态类型语言，变量不需要声明类型。"),
    Document(page_content="Python 的 GIL（全局解释器锁）确保同一时刻只有一个线程执行 Python 字节码。"),
    Document(page_content="Python 的垃圾回收使用引用计数为主、标记清除为辅的策略。"),
    Document(page_content="Rust 由 Mozilla 开发，2015 年发布 1.0 版本，注重内存安全和并发。"),
    Document(page_content="Rust 的所有权系统包含三条规则：每个值有且只有一个所有者；所有权可以转移；引用不能比被引用的值活得更久。"),
    Document(page_content="Rust 的借用检查器在编译时验证引用有效性，杜绝悬垂指针和数据竞争。"),
    Document(page_content="Java 由 James Gosling 在 Sun Microsystems 开发，1995 年发布。"),
    Document(page_content="Java 虚拟机（JVM）使 Java 代码可以跨平台运行。"),
    Document(page_content="Java 的垃圾回收自动管理内存，开发者不需要手动释放。"),
    Document(page_content="LangChain 是一个构建 LLM 应用的框架，支持模型 I/O、检索、Agent 等。"),
    Document(page_content="RAG（检索增强生成）先从知识库检索相关文档，再把文档作为上下文输入 LLM 生成回答。"),
    Document(page_content="LCEL（LangChain Expression Language）是 LangChain 的声明式组合语法，用 | 操作符串联组件。"),
]

# ─── 2. 分割 + 向量化 + 存储 ───
print("构建向量知识库...")
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
chunks = splitter.split_documents(knowledge_docs)

embeddings = LocalBertEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print(f"  文档: {len(knowledge_docs)} 篇 → 分割: {len(chunks)} 块\n")

# ─── 3. 构建 RAG 链 ───
model = ChatDeepSeek(model="deepseek-chat", temperature=0)

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个编程知识助手。根据以下资料回答问题。"
               "如果资料中没有相关信息，请说「资料中没有相关信息」。\n\n{context}"),
    ("human", "{question}"),
])

def format_docs(docs):
    """将检索到的文档合并成一段文本"""
    return "\n\n".join(doc.page_content for doc in docs)

# RAG 链的核心：检索 → 格式化 → 组装 prompt → 生成
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | model
    | StrOutputParser()
)

# ─── 4. 测试 RAG 链 ───
print("=" * 60)
print("RAG 问答测试")
print("=" * 60)

questions = [
    "Python 的 GIL 是什么？",
    "Rust 的所有权系统是什么？",
    "Java 是如何跨平台运行的？",
    "Python 的创始人是谁？",
    "什么是 RAG？",
]

for q in questions:
    print(f"\n  Q: {q}")
    print(f"  检索到的资料:")
    retrieved = retriever.invoke(q)
    for i, d in enumerate(retrieved):
        print(f"    [{i+1}] {d.page_content}")
    answer = rag_chain.invoke(q)
    print(f"  A: {answer}")
    print()

# ─── 5. 对比：不带检索直接问 ───
print("=" * 60)
print("对比：不带 RAG，直接问模型")
print("=" * 60)

plain_chain = ChatPromptTemplate.from_messages([
    ("human", "{question}"),
]) | model | StrOutputParser()

# 问一个需要私有知识库才能回答的问题
question = "Rust 的借用检查器在什么时间验证引用有效性？"
print(f"  Q: {question}")
print(f"  带 RAG: {rag_chain.invoke(question)}")
print(f"  不带:   {plain_chain.invoke(question)}")
print("\n（带 RAG 能根据知识库中的原文精确回答，不带 RAG 依赖模型训练数据）")

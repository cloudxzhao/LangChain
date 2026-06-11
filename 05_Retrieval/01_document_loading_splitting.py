"""
RAG 第一步：加载文档 + 文本分割
"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ─── 1. 手动创建文档（生产中用 Document Loader 加载 PDF/网页等）───
print("=" * 60)
print("1. 文档加载")
print("=" * 60)

documents = [
    Document(
        page_content="Python 是一种高级编程语言，由 Guido van Rossum 于 1991 年创建。"
                     "它以简洁易读的语法著称，广泛应用于 Web 开发、数据分析、人工智能等领域。",
        metadata={"source": "python_intro.txt", "page": 1},
    ),
    Document(
        page_content="Python 支持多种编程范式，包括面向对象、函数式和过程式编程。"
                     "它的标准库非常丰富，被称为「内置电池」哲学。",
        metadata={"source": "python_intro.txt", "page": 2},
    ),
    Document(
        page_content="LangChain 是一个构建 LLM 应用的框架。它提供了模型 I/O、检索、"
                     "Agent 等模块，让开发者可以快速构建复杂的 LLM 工作流。",
        metadata={"source": "langchain_intro.txt", "page": 1},
    ),
    Document(
        page_content="RAG（检索增强生成）是一种将信息检索与语言模型生成相结合的架构。"
                     "它先从外部知识库检索相关文档，再把这些文档作为上下文输入给 LLM，"
                     "让模型基于真实信息生成回答。",
        metadata={"source": "rag_intro.txt", "page": 1},
    ),
]

print(f"  共加载 {len(documents)} 个文档")
for doc in documents:
    print(f"  [{doc.metadata['source']}] {doc.page_content[:50]}...")
print()


# ─── 2. 文本分割 ───
print("=" * 60)
print("2. 文本分割 (RecursiveCharacterTextSplitter)")
print("=" * 60)

# 模拟一篇长文档
long_text = """
人工智能（Artificial Intelligence，简称 AI）是计算机科学的一个分支，
致力于创建能够模拟人类智能的系统。

机器学习的核心是让计算机从数据中学习模式，而不是显式编程。
深度学习是机器学习的一个子集，使用多层神经网络处理复杂任务。

自然语言处理（NLP）让计算机理解、生成人类语言。
Transformer 架构的出现彻底改变了 NLP 领域。

计算机视觉让计算机能够理解和处理图像和视频。
卷积神经网络（CNN）是该领域的核心技术。

强化学习通过奖惩机制让智能体在环境中学习最优策略。
AlphaGo 击败围棋世界冠军是强化学习的标志性成就。
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,      # 每块最大字符数
    chunk_overlap=10,   # 块之间重叠字符数（保持上下文连贯）
    separators=["\n\n", "\n", "。", "，", ""],  # 优先按段落切，再按句子切
)

chunks = splitter.split_text(long_text)
print(f"  原文本长度: {len(long_text)} 字符")
print(f"  分割后: {len(chunks)} 个块\n")

for i, chunk in enumerate(chunks):
    print(f"  chunk[{i}] ({len(chunk)} chars): {chunk.strip()}")
print()

# ─── 3. 分割 Document 对象（保留 metadata）───
print("=" * 60)
print("3. Document 对象分割（保留 metadata）")
print("=" * 60)

doc = Document(
    page_content=long_text,
    metadata={"source": "ai_overview.txt", "chapter": "intro"},
)
splitter_doc = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
doc_chunks = splitter_doc.split_documents([doc])

print(f"  分割前: 1 个 Document")
print(f"  分割后: {len(doc_chunks)} 个 Document")
for i, d in enumerate(doc_chunks):
    print(f"  chunk[{i}]: source={d.metadata['source']}, content={d.page_content.strip()[:40]}...")

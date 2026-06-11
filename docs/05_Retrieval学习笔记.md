# 05_Retrieval — 检索增强生成（RAG）

> **阶段定位**：构建完整 RAG 流程，从文档加载到向量检索到 LLM 生成，掌握基础知识注入技术。
> **对应代码**：`05_Retrieval/` 目录下 6 个文件。

---

## 一、知识地图

```
01_document_loading_splitting.py  → Document 对象 + RecursiveCharacterTextSplitter
02_embeddings_vectorstore.py      → Embeddings + Chroma 向量库 + Retriever
03_full_rag_chain.py              → 完整 RAG 链：检索→格式化→生成
04_advanced_retrieval.py          → MMR / MultiQuery / Compression / SelfQuery
05_document_loaders.py            → 真实文件加载器（PDF/CSV/Text/Web）
embeddings_local.py               → 本地 BERT 模型（无需网络）
```

---

## 二、核心知识点

### 2.1 RAG 完整流程

```
文档加载 → 分割成块 → Embedding 向量化 → 存入向量库
                                      ↓
用户提问 → 向量化 → 语义相似度检索 → Top-K 文档 → Prompt 注入 → LLM 生成
```

用 LCEL 链表达：
```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)
```

### 2.2 Document 对象

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Python 由 Guido van Rossum 于 1991 年创建。",
    metadata={"source": "python_intro.txt", "page": 1, "category": "python"},
)
```

- `page_content`：文档正文
- `metadata`：元数据（来源、页码、分类等），不被检索但会被保留传递

### 2.3 文本分割

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50,       # 每块最大字符数
    chunk_overlap=10,    # 块间重叠（保持上下文连贯）
    separators=["\n\n", "\n", "。", "，", ""],  # 优先级分隔符
)

chunks = splitter.split_text(long_text)          # 分割字符串
doc_chunks = splitter.split_documents([doc])     # 分割 Document（保留 metadata）
```

**关键参数理解**：
- `chunk_size`：太小丢失上下文，太大检索精度低。实践值 300~1000。
- `chunk_overlap`：让相邻块有重叠，避免关键信息正好在分界处被切断。
- `separators`：优先按段落切，再按句子，最后按单个字符。

### 2.4 Embeddings + 向量存储

```python
# 本项目使用本地 BERT 模型（无需调用 API）
from embeddings_local import LocalBertEmbeddings
embeddings = LocalBertEmbeddings()

# 也可用 OpenAI（需 API）
from langchain_openai import OpenAIEmbeddings

# 存入 Chroma 向量库
from langchain_chroma import Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="my_knowledge_base",
)

# 检索
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
```

### 2.5 检索方法

| 方法 | 返回 | 用途 |
|------|------|------|
| `similarity_search(query, k=3)` | `list[Document]` | 基础语义检索 |
| `similarity_search_with_score(query, k=3)` | `list[(Document, float)]` | 带相似度分数 |
| `max_marginal_relevance_search(query, k=3, fetch_k=6)` | `list[Document]` | 多样性检索 |
| `as_retriever().invoke(query)` | `list[Document]` | 统一检索接口 |

### 2.6 高级检索策略

#### MMR（最大边际相关性）
避免返回高度重复的结果：
```python
# lambda_mult: 0.0=纯多样性, 1.0=纯相似度, 0.5=平衡
results = vectorstore.max_marginal_relevance_search(
    query, k=3, fetch_k=6, lambda_mult=0.5,
)
```

#### MultiQueryRetriever — 多角度查询
LLM 从不同角度改写用户问题，合并检索结果：
```python
from langchain.retrievers.multi_query import MultiQueryRetriever
multi_retriever = MultiQueryRetriever.from_llm(llm=model, retriever=base_retriever)
```

#### ContextualCompression — 压缩无关内容
LLM 逐篇判断文档与问题的相关性，过滤无关内容：
```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainFilter

compressor = LLMChainFilter.from_llm(model)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)
```

#### SelfQueryRetriever — metadata 过滤
LLM 自动识别查询中的过滤条件（如"入门级"→ difficulty='beginner'）：
```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

self_query_retriever = SelfQueryRetriever.from_llm(
    llm=model, vectorstore=vectorstore,
    document_contents="编程语言文档",
    metadata_field_info=[
        AttributeInfo(name="category", description="分类", type="string"),
        AttributeInfo(name="difficulty", description="难度", type="string"),
    ],
)
```

### 2.7 文档加载器

| 加载器 | 适用格式 | 安装 |
|--------|----------|------|
| `TextLoader` | `.txt` | 内置 |
| `CSVLoader` | `.csv` | 内置 |
| `PyPDFLoader` | `.pdf` | `pip install pypdf2` |
| `WebBaseLoader` | 网页 URL | `pip install beautifulsoup4` |
| `DirectoryLoader` | 目录批量 | 内置 |
| `RecursiveUrlLoader` | 递归抓取网站 | 内置 |

---

## 三、高级 RAG 流水线

```
User Query
    ↓
MultiQueryRetriever    ← 从多角度改写查询
    ↓
SelfQueryRetriever     ← metadata 精确过滤
    ↓
VectorStore.similarity_search(k=10)  ← 粗检
    ↓
MMR                    ← 去冗余（保留 5 个）
    ↓
ContextualCompression  ← LLM 过滤无关内容（保留 3 个）
    ↓
Prompt + LLM           ← 生成回答
```

---

## 四、关键设计决策

1. **chunk_size 选多大**：语义完整性 vs 检索精度。中文推荐 300~800 字符。
2. **embedding 模型选什么**：本地 → BERT/HuggingFace，API → OpenAI text-embedding-3-small。
3. **检索策略组合**：基础检索够用 → `similarity_search`；结果太雷同 → 加 MMR；相关度低 → 加 Compression。

---

## 五、核心 API 速查

```python
# Document
from langchain_core.documents import Document

# 分割
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embedding + 向量库
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 高级检索
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.self_query.base import SelfQueryRetriever

# 文档加载
from langchain_community.document_loaders import (
    TextLoader, CSVLoader, PyPDFLoader, WebBaseLoader, DirectoryLoader,
)
```

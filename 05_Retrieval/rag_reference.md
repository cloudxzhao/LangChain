# RAG (Retrieval Augmented Generation) 参考

## 一、什么是 RAG

RAG = **检索 + 生成**。先从外部知识库检索相关文档，再把文档作为上下文输入 LLM 生成回答。

```
用户问题
    │
    ▼
┌──────────────┐
│    Retriever  │  ← 从向量库中找到最相关的文档块
└──────┬───────┘
       │ 检索到的文档
       ▼
┌──────────────┐
│  LLM + 上下文 │  ← 文档 + 问题 → 生成回答
└──────────────┘
    │
    ▼
   回答
```

**为什么要 RAG？**

| 问题 | 纯 LLM | RAG |
|------|--------|-----|
| 知识过时 | 训练数据截止日期前的知识 | 知识库随时更新 |
| 私有数据 | 不可用 | 公司内部文档、数据库 |
| 幻觉 | 可能编造 | 基于检索到的真实文档 |
| 可验证 | 无法追溯来源 | 可以展示引用的原文 |

## 二、完整的 RAG 流程

```
原始文档 → 分割 → 向量化 → 存入向量库
                                       
用户问题 → 向量化 → 向量库搜索 → 取 top-k → 组装 prompt → LLM → 回答
```

## 三、各组件详解

### 3.1 Document

```python
from langchain_core.documents import Document

Document(
    page_content="这是文档的文本内容...",
    metadata={"source": "file.txt", "page": 1, "author": "张三"},
)
```

### 3.2 文本分割

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # 每块字符数
    chunk_overlap=50,     # 块之间重叠字符数
    separators=["\n\n", "\n", "。", "，", " "],  # 优先按什么切
)

chunks = splitter.split_documents(docs)   # 保留 metadata
chunks = splitter.split_text(text)         # 仅文本
```

### 3.3 Embeddings

文本 ↔ 向量的转换。语义相似的文本在向量空间中距离更近。

```python
embeddings.embed_query("问题文本")     # → [0.1, 0.2, ...]
embeddings.embed_documents(["文档1", "文档2"])  # → [[...], [...]]
```

### 3.4 向量存储

```python
from langchain_chroma import Chroma

# 创建
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
)

# 检索
vectorstore.similarity_search(query, k=3)            # 返回文档
vectorstore.similarity_search_with_score(query, k=3)  # 返回文档 + 相似度分数
```

### 3.5 Retriever

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 直接调用
docs = retriever.invoke("问题")
# docs → [Document, Document, Document] 按相似度排序
```

### 3.6 RAG 链

```python
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | ChatPromptTemplate.from_messages([
        ("system", "根据以下资料回答问题。{context}"),
        ("human", "{question}"),
    ])
    | model
    | StrOutputParser()
)
```

## 四、RAG 链的数据流

```
输入: {"question": "Python 的 GIL 是什么？"}

步骤1: retriever.invoke("Python 的 GIL 是什么？") → [Doc1, Doc2, Doc3]
步骤2: format_docs([Doc1, Doc2, Doc3]) → "Python 的 GIL 确保..."
步骤3: prompt.invoke({"context": "...", "question": "..."}) → ChatPromptValue
步骤4: model.invoke(...) → AIMessage
步骤5: parser.invoke(...) → "GIL 是全局解释器锁..."
```

## 五、带 RAG 与不带 RAG 的对比

| 对比维度 | 带 RAG | 不带 RAG |
|---------|--------|----------|
| 知识来源 | 提供的文档 | 模型训练数据 |
| 可控性 | 修改知识库即可 | 无法控制，除非重新训练 |
| 幻觉风险 | 低（有原文约束） | 高 |
| 时效性 | 知识库随时更新 | 截止于训练日期 |
| 引用追溯 | 可标注来源 | 无法追溯 |
| 私有数据 | 支持 | 不支持 |

**实测结论：**
- 检索到相关文档 → 模型会基于文档准确回答
- 检索到不相关文档 → 模型会说"资料中没有相关信息"
- 不带 RAG → 模型依赖训练数据，可能回答更全面但不可控

## 六、常见问题

| 问题 | 原因 | 对策 |
|------|------|------|
| 检索结果不相关 | Embedding 模型质量差 / 文档分块不合理 | 换更好的 embedding 模型 / 调整 chunk_size |
| 回答太长 | 检索到太多文档 | 调小 k 值 |
| 回答缺少关键信息 | 知识库中缺少该内容 | 补充知识库 |
| 模型忽略检索结果 | prompt 中被检索结果干扰 | 优化 system prompt，强调"只根据资料回答" |

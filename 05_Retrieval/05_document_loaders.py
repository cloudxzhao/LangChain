"""
RAG 真实文档加载器：Text / CSV / PDF / Web

之前用 Document(page_content=...) 手动创建文档，实际项目中需要从文件加载。
本示例展示 4 种常见加载器：

注意：PDF 加载需要 PyPDF2 或 pdfplumber，未安装时演示会跳过
"""
import os
import tempfile
from dotenv import load_dotenv

load_dotenv("../.env")


# ════════════════════════════════════════════════════════
# 1. TextLoader — 加载纯文本文件
# ════════════════════════════════════════════════════════
print("=" * 60)
print("1. TextLoader — 加载 .txt 文件")
print("=" * 60)

from langchain_community.document_loaders import TextLoader

# 创建临时文本文件演示
with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
    f.write("LangChain 1.x 学习笔记\n\n")
    f.write("第1章：模型I/O\n")
    f.write("ChatModel 是 LangChain 的核心接口，提供统一的模型调用方式。\n")
    f.write("支持 invoke、stream、batch 等多种调用模式。\n\n")
    f.write("第2章：提示模板\n")
    f.write("ChatPromptTemplate 支持多消息模板，MessagesPlaceholder 为历史消息留位置。\n")
    f.write("Few-shot prompting 能显著提升模型输出的格式一致性。\n")
    tmp_txt = f.name

loader = TextLoader(tmp_txt, encoding="utf-8")
txt_docs = loader.load()
print(f"  加载了 {len(txt_docs)} 个文档")
print(f"  内容预览: {txt_docs[0].page_content[:80]}...")
print(f"  metadata: {txt_docs[0].metadata}")
os.unlink(tmp_txt)
print()


# ════════════════════════════════════════════════════════
# 2. CSVLoader — 加载 CSV 数据
# ════════════════════════════════════════════════════════
print("=" * 60)
print("2. CSVLoader — 加载 CSV 表格")
print("=" * 60)

from langchain_community.document_loaders import CSVLoader

csv_content = """name,age,city,role
张三,28,北京,后端工程师
李四,32,上海,数据科学家
王五,25,深圳,前端工程师
赵六,30,杭州,产品经理"""

with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as f:
    f.write(csv_content)
    tmp_csv = f.name

csv_loader = CSVLoader(file_path=tmp_csv, encoding="utf-8")
csv_docs = csv_loader.load()
print(f"  加载了 {len(csv_docs)} 条记录")
for doc in csv_docs:
    print(f"    {doc.page_content}")
os.unlink(tmp_csv)
print()


# ════════════════════════════════════════════════════════
# 3. PyPDFLoader — 加载 PDF 文件
# ════════════════════════════════════════════════════════
print("=" * 60)
print("3. PyPDFLoader — 加载 PDF 文件")
print("=" * 60)

try:
    from langchain_community.document_loaders import PyPDFLoader
    pdf_path = os.path.join(os.path.dirname(__file__), "..", "docs", "pdf", "langchain-ref-card.pdf")
    # 如果 docs/pdf 下有 PDF 文件就用，否则创建演示用 PDF
    pdf_files = [f for f in os.listdir(os.path.join(os.path.dirname(__file__), "..", "docs", "pdf"))
                 if f.endswith('.pdf')]
    if pdf_files:
        pdf_path = os.path.join(os.path.dirname(__file__), "..", "docs", "pdf", pdf_files[0])
        pdf_loader = PyPDFLoader(pdf_path)
        pdf_docs = pdf_loader.load()
        print(f"  文件: {pdf_files[0]}")
        print(f"  加载了 {len(pdf_docs)} 页")
        for i, doc in enumerate(pdf_docs):
            print(f"    page[{i+1}] ({len(doc.page_content)} chars): {doc.page_content[:60]}...")
    else:
        print("  📁 docs/pdf 目录下没有 PDF 文件，跳过 PDF 加载演示")
        print("  PyPDFLoader 用法示例:")
        print("    from langchain_community.document_loaders import PyPDFLoader")
        print("    loader = PyPDFLoader('path/to/file.pdf')")
        print("    docs = loader.load()  # 每页一个 Document")
        print("    # 支持 loader.load_and_split() 直接分割")
except ImportError:
    print("  PyPDF2 未安装，跳过 PDF 演示")
    print("  安装: pip install pypdf2")
    print("  PyPDFLoader 用法同上")
print()


# ════════════════════════════════════════════════════════
# 4. WebBaseLoader — 加载网页内容
# ════════════════════════════════════════════════════════
print("=" * 60)
print("4. WebBaseLoader — 加载网页")
print("=" * 60)

from langchain_community.document_loaders import WebBaseLoader

# 注意：WebBaseLoader 需要网络，这里展示用法但不实际请求
print("  WebBaseLoader 用法示例:")
print("    from langchain_community.document_loaders import WebBaseLoader")
print("    loader = WebBaseLoader('https://python.org')")
print("    docs = loader.load()              # 加载单个页面")
print()
print("  批量加载:")
print("    loader = WebBaseLoader([")
print("        'https://python.org',")
print("        'https://docs.python.org',")
print("    ])")
print("    docs = loader.load()  # 并发加载")
print()


# ════════════════════════════════════════════════════════
# 5. DirectoryLoader — 加载整个目录
# ════════════════════════════════════════════════════════
print("=" * 60)
print("5. DirectoryLoader — 批量加载目录")
print("=" * 60)

from langchain_community.document_loaders import DirectoryLoader, TextLoader

print("  DirectoryLoader 用法示例:")
print("    from langchain_community.document_loaders import DirectoryLoader, TextLoader")
print("    loader = DirectoryLoader(")
print("        './data/',")
print("        glob='**/*.txt',              # 匹配所有 txt 文件")
print("        loader_cls=TextLoader,        # 用 TextLoader 加载每个文件")
print("        show_progress=True,           # 显示进度条")
print("    )")
print("    docs = loader.load()")
print()


# ════════════════════════════════════════════════════════
# 6. RecursiveUrlLoader — 递归抓取网站
# ════════════════════════════════════════════════════════
print("=" * 60)
print("6. RecursiveUrlLoader — 递归抓取网站（文档站常用）")
print("=" * 60)

print("  RecursiveUrlLoader 用法示例:")
print("    from langchain_community.document_loaders import RecursiveUrlLoader")
print("    loader = RecursiveUrlLoader(")
print("        url='https://docs.python.org/3/',")
print("        max_depth=2,                  # 最多递归 2 层")
print("        extractor=lambda x: x,        # 提取逻辑")
print("    )")
print("    docs = loader.load()")
print()


# ════════════════════════════════════════════════════════
# 7. 常用加载器速查
# ════════════════════════════════════════════════════════
print("=" * 60)
print("7. 常用 Document Loader 速查")
print("=" * 60)
print("""
  ┌───────────────────────┬──────────────────────────────────────┐
  │ 加载器                 │ 适用格式                               │
  ├───────────────────────┼──────────────────────────────────────┤
  │ TextLoader            │ .txt 纯文本                           │
  │ CSVLoader             │ .csv 表格数据                         │
  │ PyPDFLoader           │ .pdf 文档                             │
  │ UnstructuredMarkdownL │ .md Markdown                          │
  │ JSONLoader            │ .json JSON 文件                       │
  │ WebBaseLoader         │ 单个网页 URL                          │
  │ RecursiveUrlLoader    │ 递归抓取整个文档站                      │
  │ DirectoryLoader       │ 批量加载目录下所有文件                   │
  │ UnstructuredFileLoader│ 通用加载器，自动识格式                   │
  │ SeleniumURLLoader     │ JavaScript 渲染的页面                  │
  │ NotionDBLoader        │ Notion 数据库                         │
  │ GitLoader             │ Git 仓库                              │
  │ SlackDirectoryLoader  │ Slack 导出的聊天记录                   │
  └───────────────────────┴──────────────────────────────────────┘

  推荐的生产级加载流程：
    1. UnstructuredFileLoader → 自动识别格式
    2. RecursiveCharacterTextSplitter → 分割
    3. 存入向量库 → 建立索引
""")

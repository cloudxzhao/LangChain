# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LangChain 1.x 学习项目，按阶段模块化组织代码。目标是从基础 Model I/O → PromptTemplate → OutputParser → Tools → LCEL → Retrieval → LangGraph Agent 逐步深入。

## 学习文档

每个模块配有详细学习笔记，位于 `docs/` 目录：

| 文档 | 内容 |
|------|------|
| `docs/LangChain学习导航.md` | 四阶段学习路径、资源推荐、总索引 |
| `docs/00_model_io学习笔记.md` | 模型创建、调用模式、消息类型、structured output、stream modes |
| `docs/01_PromptTemplate学习笔记.md` | ChatPromptTemplate、MessagesPlaceholder、Few-Shot 提示 |
| `docs/02_OutputParser学习笔记.md` | 内置解析器、Pydantic、with_structured_output、容错 |
| `docs/03_tools学习笔记.md` | @tool 装饰器、bind_tools、BaseTool、async 工具 |
| `docs/04_LCEL学习笔记.md` | Runnable 体系、并行/分支/透传、生产级特性 |
| `docs/05_Retrieval学习笔记.md` | RAG 完整流程、高级检索策略、文档加载器 |
| `docs/06_Agent学习笔记.md` | ReAct、Memory、HITL、自定义 Graph、流式、多 Agent |

## 目录结构

```
00_model_io/        # 阶段1: 模型 I/O（8 个示例：基础→structured output→stream modes）
01_PromptTemplate/  # 阶段1: 提示模板（2 个示例：基础→few-shot）
02_OutputParser/    # 阶段1: 输出解析器（4 个示例：基础→Pydantic→with_structured_output）
03_tools/           # 阶段1: 工具定义（3 个示例：基础→Pydantic args→async/BaseTool）
04_LCEL/            # 阶段1: LangChain 表达式语言（3 个示例：基础→进阶→生产级特性）
05_Retrieval/       # 阶段2: RAG 检索增强生成（6 个文件：加载→分割→向量→完整RAG→高级检索）
06_Agent/           # 阶段3: LangGraph Agent（6 个示例：ReAct→Memory→HITL→自定义→流式→多Agent）
docs/               # 学习资料与导航文档（7 份模块笔记 + 1 份总导航）
.env                # API 密钥配置（OpenAI / DeepSeek）
```

## 关键依赖

- `langchain` / `langchain-core` — LangChain 核心库
- `langchain-openai` / `langchain_deepseek` — 模型提供商 SDK
- `python-dotenv` — 环境变量加载

## 运行方式

```bash
# 从项目根目录运行示例
python 00_model_io/01_init_chat_model_deepseek.py

# 脚本内使用相对路径加载 .env: load_dotenv("../.env")
# 如果从根目录运行，传 ".." 路径；如果直接在模块目录内运行，调整路径
```

## 代码规范

- 示例代码同时展示 **统一工厂函数**（`init_chat_model`）和 **特定提供商类**（如 `ChatDeepSeek`、`ChatOpenAI`）两种调用方式
- 模块目录预留了 01~04 的编号顺序，新加示例按 `NN_xxx.py` 格式命名
- API 密钥仅存储在 `.env`，代码中通过 `dotenv` 或环境变量读取，不硬编码

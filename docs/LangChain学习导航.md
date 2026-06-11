
Z很高兴看到你开始系统学习 **LangChain 1.x** 和 Agent 开发。作为 Agent 开发工程师，我帮你梳理一条清晰、务实的学习导航，重点会放在 **1.x 时代最核心的变化：以 LangGraph 为核心的 Agent 构建范式**。

> 注：截至 2026 年中，LangChain 1.x 已发布稳定版，生态由 `langchain-core`、`langchain`、`langgraph`、`LangSmith` 等组成。Agent 开发已从旧版 `AgentExecutor` 全面转向基于图的、可控的 LangGraph Agent 架构。

---

## 一、先理解 1.x 生态与 Agent 新范式

在 1.x 版本中，你需要明确几个基本认识：

- **LangChain** 不再是“一个框架管全部”，而是**连接模型、工具、数据的基础库**，提供统一接口。
- **LangGraph** 是构建**可控、有状态、可定制 Agent** 的核心引擎，也是学习重心。
- **LangSmith** 是官方可观测性/调试平台，开发 Agent 几乎必用。
- **Agent 开发 ≠ 调用一个 “AgentExecutor”**，而是用**状态图**显式设计决策流程、循环、分支、人机协同。

所以，你的学习导航会**以 LangGraph 为主线**，LangChain 作为它的“工具箱”。

---

## 二、四阶段学习导航

### 阶段 1：LangChain 核心基础（搞懂 Agent 用的零件）
**时间**：1～2 天  
**目标**：能流畅定义模型、工具、提示，并理解“链”的思想。

**重点模块**：

- **模型 I/O**：`ChatOpenAI` 等 ChatModel 的统一调用，理解 `AIMessage`、`HumanMessage`、`ToolMessage` 等消息类型。
- **提示模板**：`ChatPromptTemplate`，尤其要会用 `MessagesPlaceholder` 为历史消息留位置。
- **输出解析器**：`StrOutputParser`、`PydanticOutputParser`，了解结构化输出在 Agent 中的重要性。
- **工具定义**：用 `@tool` 装饰器自定义工具，理解工具输入 Schema 对模型调用至关重要。
- **LCEL（LangChain 表达式语言）**：会用 `|` 构建简单的 Runnable 序列，Agent 中的节点逻辑常基于此。

**必做练习**：  
写一个 chain：接收用户问题 → 决定是否调用一个搜索工具 → 用搜索到的上下文回答。全程用代码手动拼接消息和工具结果，体会 Agent 循环的本质。

---

### 阶段 2：LangGraph 核心概念（Agent 的骨架）
**时间**：2～3 天  
**目标**：能用状态图搭建一个最简 Agent 循环。

这是整个学习最关键的一环。LangGraph 三要素：

- **`State`（状态）**：通常是一个 TypedDict，包含 `messages` 列表（消息历史）等。所有节点共享此状态。
- **`Nodes`（节点）**：Python 函数，接收 State，返回 State 的更新。比如 `call_model` 节点、`execute_tools` 节点。
- **`Edges`（边）**：决定执行流，包括普通边和**条件边**（`add_conditional_edges`）。条件边是 Agent 决策的关键：根据模型输出判断下一步是调用工具还是结束。

**核心要掌握**：
- 构建一个 **ReAct 循环图**：  
  `agent -> conditional_edge -> tools / END -> agent -> ...`
- **`ToolNode`**：LangGraph 内置节点，自动处理工具调用并将结果包装成 `ToolMessage`。
- **`checkpointer`（检查点）**：实现多轮对话记忆、暂停恢复、人机协同的基础。理解 `MemorySaver` 或 SqliteSaver。
- **`interrupt`（中断）**：在危险工具执行前暂停等待人工批准。

**必做练习**：  
用 LangGraph 复现一个经典的“带搜索工具的聊天 Agent”，要求支持多轮对话记忆，并在工具调用前可人工确认。

---

### 阶段 3：Agent 模式与实战设计（灵魂所在）
**时间**：3～5 天  
**目标**：能根据业务需求设计合适的 Agent 架构，不再局限于简单的 ReAct。

LangGraph 的灵活性允许你实现各种 Agent 模式：

- **ReAct Agent**：上面的基础循环，适合简单工具调用。
- **Plan-and-Execute Agent**：一个 Planner 生成步骤列表，另一个 Executor 逐步执行并更新计划。需要设计更复杂的状态图。
- **Multi-Agent 协作**：多个 Agent 作为图的不同节点或子图，通过状态传递协作。例如 Supervisor Agent 调度写作 Agent 和编程 Agent。
- **Reflection / Critique**：在图中加入反思节点，让 Agent 对自身输出进行自我修正。
- **Human-in-the-loop**：在关键节点设置中断，由人输入反馈或批准，再继续执行。

**学习方法**：
- 直接研究 **LangGraph 官方文档的 “Agent Architectures” 章节**，每种模式都有可运行的代码模板。
- 拆解 **LangGraph 的 “How-to Guides”**，如“添加记忆”、“分支”、“动态中断”。
- 尝试对一个你熟悉的场景（比如智能客服、代码助手）画出状态图，然后用代码实现。

---

### 阶段 4：生产化与调试（让 Agent 真正可用）
**时间**：持续，贯穿开发始终  
**目标**：Agent 可控、可观测、可迭代。

- **流式输出**：`astream_events` 或 `stream_mode="updates"` 实现 token 级别的流式返回，改善体验。
- **LangSmith 深度集成**：给每一步设置 `run_name` 或 `tags`，在 LangSmith 中跟踪整个 Agent 图执行轨迹。学会用 LangSmith 调试“模型为什么不调用工具”“为什么会循环”等诡问题。
- **记忆管理**：除了简单的消息列表，可引入长期记忆（如向量存储）或摘要记忆，通过自定义 State 和节点实现。
- **安全与成本控制**：设置递归限制（`recursion_limit`）、工具调用次数上限、敏感操作授权。
- **部署**：LangGraph 应用可部署为 API 服务（LangGraph Cloud / 自托管），支持异步持久化执行。

---

## 三、最佳学习资源（按优先级）

1. **LangGraph 官方文档**（尤其 “Quick Start” 和 “How-to”）  
   - 地址：`https://langchain-ai.github.io/langgraph/`  
   - 这是你待得最久的地方，代码范例很完善。

2. **LangChain Academy - “Introduction to LangGraph” 课程**  
   - 免费、互动式，带着你一步步构建 Agent，非常推荐。

3. **DeepLearning.AI 的 “LangGraph 用于 Agent 与多Agent系统” 短课程**  
   - 由 Harrison Chase 主讲，覆盖 Supervisor、Hierarchical 等多种多 Agent 模式。

4. **LangChain 官方 Cookbook**  
   - `https://github.com/langchain-ai/langchain/tree/master/cookbook`  
   - 里面有大量端到端 Agent 示例，如 SQL Agent、研究助手等。

5. **LangChain 1.x 迁移指南**  
   - 从旧版迁移过来的话，必读，能理解设计理念的变化。

---

## 四、给你几点“工程师级”建议

- **抛弃旧版 `AgentExecutor` 的思维**：1.x 的 Agent 是显式图，你拥有完全控制权。
- **多画状态图再写代码**：把 Agent 决策流程画成流程图，LangGraph 的 API 就是图的代码化。
- **善用 LangSmith 回放**：调试时，把一次错误执行保存下来，反复回放修改代码，效率大增。
- **从单步工具调用开始，逐步加复杂度**：不要一开始就追求多Agent，先让一个 Agent 稳定执行 3～5 个工具。

学习 LangChain 1.x 做 Agent，本质上就是 **”用 LangGraph 设计可控的智能体工作流”** 。沿着这个导航扎实走下来，你不仅能做出 Demo，更具备了生产级 Agent 的构建能力。

有任何具体模块卡住了，欢迎随时来问，我们继续拆解细节。祝你学习顺利！

---

## 五、详细学习笔记（按模块）

每个模块都有独立的学习笔记文档，配合代码示例阅读加深理解：

| 模块 | 学习笔记 | 代码文件数 | 核心主题 |
|------|----------|-----------|----------|
| 00_model_io | [00_model_io学习笔记.md](./00_model_io学习笔记.md) | 8 个 | 模型创建、四种调用模式、消息类型体系、多轮对话、structured output、流式输出 |
| 01_PromptTemplate | [01_PromptTemplate学习笔记.md](./01_PromptTemplate学习笔记.md) | 2 个 | ChatPromptTemplate、MessagesPlaceholder、partial、Few-Shot 提示 |
| 02_OutputParser | [02_OutputParser学习笔记.md](./02_OutputParser学习笔记.md) | 4 个 | 内置解析器、PydanticOutputParser、with_structured_output、容错机制 |
| 03_tools | [03_tools学习笔记.md](./03_tools学习笔记.md) | 3 个 | @tool 装饰器、bind_tools、Pydantic 参数、BaseTool、async 工具 |
| 04_LCEL | [04_LCEL学习笔记.md](./04_LCEL学习笔记.md) | 3 个 | Runnable 体系、并行/分支/透传、生产级特性（fallback/retry/listener） |
| 05_Retrieval | [05_Retrieval学习笔记.md](./05_Retrieval学习笔记.md) | 6 个 | RAG 完整流程、高级检索策略、真实文档加载器 |
| 06_Agent | [06_Agent学习笔记.md](./06_Agent学习笔记.md) | 6 个 | ReAct、Memory、Human-in-the-Loop、自定义 Graph、流式输出、多 Agent 协作 |

### 建议阅读顺序

```
1. 先看本导航 → 建立全局视野
2. 按模块 00→01→02→03→04→05→06 顺序学习代码
3. 每学一个模块后阅读对应的”学习笔记”巩固
4. 关键模块（00/04/06）可反复复习
```
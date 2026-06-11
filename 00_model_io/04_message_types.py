"""
LangChain 核心消息类型：HumanMessage / AIMessage / SystemMessage / ToolMessage
"""
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek

load_dotenv("../.env")

model = ChatDeepSeek(model="deepseek-chat", temperature=0.3)

# ─── 1. 各消息类型长什么样 ───
print("=" * 60)
print("消息类型基础")
print("=" * 60)

msg_user = HumanMessage(content="你好")
msg_ai = AIMessage(content="你好！有什么可以帮助你的？")
msg_system = SystemMessage(content="你是一个专业的编程助手")
msg_tool = ToolMessage(content='{"result": 42}', tool_call_id="call_123")

print(f"HumanMessage:  type={msg_user.type!r}, content={msg_user.content!r}")
print(f"AIMessage:     type={msg_ai.type!r}, content={msg_ai.content!r}")
print(f"SystemMessage: type={msg_system.type!r}, content={msg_system.content!r}")
print(f"ToolMessage:   type={msg_tool.type!r}, content={msg_tool.content!r}, tool_call_id={msg_tool.tool_call_id}")
print()

# ─── 2. 传给模型的本质就是消息列表 ───
print("=" * 60)
print("传入消息列表 = 多轮对话")
print("=" * 60)

messages = [
    SystemMessage(content="你是一个简洁的助手，每次回答不超过 30 个字。"),
    HumanMessage(content="你是谁？"),
    AIMessage(content="我是一个AI助手。"),
    HumanMessage(content="1+1等于几？"),
]
response = model.invoke(messages)
print(f"输入 {len(messages)} 条消息 → 输出: {response.content}\n")

# ─── 3. 从模型响应中获取结构化信息 ───
print("=" * 60)
print("AIMessage 的附加属性")
print("=" * 60)

resp = model.invoke([HumanMessage(content="推荐三本编程书，用JSON格式返回")])
print(f"content:    {resp.content}")
print(f"type:       {resp.type}")
print(f"id:         {resp.id}")
print(f"usage_metadata: {resp.usage_metadata}")
print()

# ─── 4. type 的快捷创建方式 ───
print("=" * 60)
print("通过 type 字符串创建（等价）")
print("=" * 60)

msg_map = {
    "human": "用户消息",
    "ai": "AI回复",
    "system": "系统指令",
}
for msg_type, text in msg_map.items():
    from langchain_core.messages import message_to_dict
    msg = HumanMessage(content=text) if msg_type == "human" else (
        AIMessage(content=text) if msg_type == "ai" else SystemMessage(content=text)
    )
    print(f"  {msg_type:8s} → {msg.__class__.__name__}: {msg.content}")

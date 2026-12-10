from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm


# Human-in-the-loop（HITL，人工参与循环/人机协同/人工审批/人工介入/人工审查）是一种在 AI Agent 执行关键操作时引入人工监督的机制。其核心理念很简单：有些操作不应该由 AI 独立完成。
# 当模型提议执行涉及敏感数据的操作时——比如删除数据库记录、发送对外通知、执行资金交易——HITL 中间件可以暂停 Agent 的执行，等待真人做出决策后再继续。

# HITL在LangChain中是通过Middleware（中间件）和LangGraph的 Persistence（持久化） 两层机制配合实现的。
# 中间件负责在工具调用前拦截并发出中断信号（interrupt），持久化层则负责保存 Agent 在中断点的完整状态，使得执行可以在等待数小时甚至数天后无缝恢复。这两者缺一不可：
# 没有中间件就无法主动中断，没有持久化就无法安全恢复。


#  1定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息
    """
    return f"{city}的天气是晴天, 25摄氏度"


@tool
def read_file(file_path: str) -> str:
    """读取指定文件内容
    """
    return f"{file_path}的文件内容已读取"  # 这里只是个示例，实际应用中需要读取文件内容


@tool
def delete_file(file_path: str) -> str:
    """删除指定文件内容
    """
    return f"{file_path}的文件已删除"  # 这里只是个示例，实际应用中需要删除文件内容


agent = create_agent(
    model=deepseek_llm,
    tools=[get_weather, read_file, delete_file],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "delete_file": True,  # 删除文件需要人工确认
                "read_file": False,  # 读取文件不需要人工确认
            },
            description_prefix="需要人工确认,是否确认删除文件",
        )
    ],
    checkpointer=InMemorySaver(),
    system_prompt="你是一个智能助手, 可以回答用户问题"
)

config = {"configurable": {"thread_id": "sessions_005"}}

resp = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "先帮我查询一下北京的天气,然后帮我读一下文件 /home/user/file.txt,最后删除文件 /home/user/file.txt"},
        ],
    },
    config=config,
    version="v2",  # version="v2" 是 LangGraph invoke() 的"返回结果格式版本"开关
)

# ❌ 直接 print(resp)
# ✅ 打印关键字段
print("values:", resp.get("messages", [])[-1].content if isinstance(resp, dict) else resp)
print("interrupts:", resp.interrupts)  # ⭐ v2 特有

# interrupts: (Interrupt(value={'action_requests': [{'name': 'delete_file', 'args': {'file_path': '/home/user/file.txt'}, 'description': "需要人工确认,是否确认删除文件\n\nTool: delete_file\nArgs: {'file_path': '/home/user/file.txt'}"}],
# 'review_configs': [{'action_name': 'delete_file', 'allowed_decisions': ['approve', 'edit', 'reject', 'respond']}]}, id='d2dc8577a2afcbe0f1ce218bc8505500'),)

# 断信息包含两部分：
# action_requests：需要审批的操作列表，每个操作包含工具名称、参数和描述。如果模型执行过程中涉及到多个工具中断，这里将会看到多条内容。
# review_configs：每个操作对应的审批配置，说明该操作允许哪些决策类型。



print("结构:", type(resp))  # ⭐ 先看清它是什么
#  [{'action_name': 'delete_file', 'allowed_decisions': ['approve', 'edit', 'reject']}]

# 查看是否触发中断
if resp.interrupts:
    req = resp.interrupts[0].value["action_requests"][0]
    print("\n" + "=" * 60)
    print(f"agent已经暂停,等待人工确认中...")
    print("\n" + "=" * 60)
    print(f"待确认操作: {req['name']}")
    print(f"参数: {req['args']}")
    print(f"描述: {req['description']}")
else:
    print(f"\n agent回复: {resp.value['messages'][-1].content}")

print("\n" + "=" * 60)
print("模拟人工确认删除文件 approve 批准  reject 拒绝")

resp1 = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    # Command(resume={"decisions": [{"type": "reject"}]}),
    config=config,
    version="v2",  # version="v2" 是 LangGraph invoke() 的"返回结果格式版本"开关
)

print("resp1", resp1)
print(resp1.value["messages"][-1].content)


# 使用HumanInTheLoopMiddleware 建议将langchain版本升级到1.3.2+（可以使用pip install --upgrade langchain命令升级），避免后续程序报错。
# HumanInTheLoopMiddleware 中给某个工具设置True，等价于允许所有中断决策类型（'approve', 'edit', 'reject', 'respond'），关于中断决策类型参考后续小节。
# “description_prefix”是中断操作描述，关于更多参数参考后续小节。
# 在调用Agent时，传入了“version=v2”，该参数是LangGraph的API版本参数，控制 invoke() /stream()的返回值格式。如果要使用 HITL，必须传 `version="v2"，否则拿不到 result.interrupts，无法处理中断消息，设置该参数后，agent.invoke返回GraphOutput对象，这是 LangGraph 在 v2 版本中专门为中断场景设计的输出格式——GraphOutput 将"正常输出"（.value）和"中断信号"（.interrupts）分离，互不干扰。
# 模拟人工确认消息时，调用Agent传入“Command(resume=...)”做出决策类型，进行响应中断并恢复对话，关于Command响应不同决策的写法参考后续小节。
# HITL 依赖 LangGraph 的持久化层来保存和恢复图状态，调用 Agent 时必须传入包含 thread_id 的 config，用于关联到特定的对话线程——同一个线程 ID 才能找到之前保存的状态。

# 通过以上案例，可以看到HITL的核心机制并不复杂，其原理可以拆解为三个步骤：
# 1. Agent 调用模型生成回复，模型中可能包含工具调用请求。
# 2. 中间件检查工具调用，如果某个工具被配置为需要人工介入，则调用 LangGraph 的 interrupt() 函数发出中断信号，Agent 执行在此暂停。
# 3. 外部系统获取中断信息，人工做出决策后，通过 Command(resume=...) 恢复 Agent 执行。LangGraph 从检查点加载之前的图状态，中间件根据人工决策决定是执行工具、修改参数后执行、跳过工具还是返回人工回复。
# 从实现层面看，HITL 中间件内部创建 after_model 钩子函数，该函数内处理中断及中断响应——即模型生成响应之后、工具实际执行之前。这个位置非常巧妙：模型已经完成了推理和决策，但工具尚未真正执行，因此在执行前的瞬间插入审批流程，既不影响模型推理过程，又能确保敏感工具不会未经审批就执行。


# interrupt_on 是一个字典，键为工具名称，值为中断配置。值有三种可能：
# True：对该工具启用中断，允许所有四种决策类型。
# False：对该工具禁用中断，工具调用自动放行。
# InterruptOnConfig 对象：精细控制，可指定 allowed_decisions（允许的决策类型列表）和 description（自定义描述文本）。
# description_prefix 是中断消息的前缀，会被拼接到完整的提示信息中，例如 "Tool execution pending approval: execute_sql with query='DELETE FROM...'"。单个工具可以通过 InterruptOnConfig 的 description 字段覆盖此前缀。
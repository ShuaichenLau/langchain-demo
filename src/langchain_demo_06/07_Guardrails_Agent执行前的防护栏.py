

"""
这里通过@before_agent 中间件实现自定义Agent执行前的防护栏
@before_agent 中间件在Agent每次调用开始时执行一次, 适用于会话级别的检查, 如身份验证/频率限制/或者拦截包含违禁关键词的请求
一旦校验失败,恶意通过jump_to="end"来直接跳过Agent的执行逻辑,返回预设的拒绝消息

模拟社区论坛的内容审核, 使用@before_agent 中间件在用户输入进入模型处理之前做关键词检查
"""
from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent
from langchain_core.tools import tool
from langgraph.runtime import Runtime

from langchain_demo.my_llm import deepseek_llm

# 违禁关键词列表
BANNED_KEYWORDS=[
    "暴力","枪支","毒品","色情","赌博"
]

@before_agent(can_jump_to=["end"])
def content_input_filter(state:AgentState, runtime:Runtime)->dict[str,Any]|None:
    """
    输入内容过滤器(确定性守卫)
    在模型处理之前先检查用户输入是否包含违禁关键词
    如果命中关键词.直接阻断并返回提示: 不执行后续处理
    Args:
        state:
        runtime:

    Returns:

    """
    print(f" state: {state}")
    first_message = state["messages"][-1]
    content = first_message.content
    for keyword in BANNED_KEYWORDS:
        if keyword in content:
            print(f" 检测到违禁词{keyword}, 拦截用户输入.........")
            return {
                "messages":[{
                    "role":"user",
                    "content":f"您的输入包含违禁内容[{keyword}],请修改后重新提交 "
                }],
                "jump_to":"end" # 阻断后续处理
            }
    return None

@tool
def publish_post(topic:str)->str:
    """
    根据主题发布帖子
    """
    return f"已发布[{topic}]的帖子"


agent = create_agent(
    model=deepseek_llm,
    tools=[publish_post],
    middleware=[content_input_filter],
    system_prompt="你是一个社区论坛内容助手,可以生成对应主题的帖子并发布",

)

resp = agent.invoke({
    "messages":[{"role":"user","content":"帮我写一份关于AI技术的帖子并发布. 限制50字"}]
})

print(f"75  resp \n {resp}")

print(f" final resp \n {resp['messages'][-1].content}")


print(f"********************************************************************************************")



resp1 = agent.invoke({
    "messages":[{"role":"user","content":"帮我写一份关于暴力美学的作文并发布. 限制100字"}]
})

print(f"86  resp1 \n {resp1}")

print(f" final resp1 \n {resp1['messages'][-1].content}")


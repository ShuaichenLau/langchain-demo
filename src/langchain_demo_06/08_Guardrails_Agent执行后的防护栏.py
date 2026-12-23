"""
自定义Agent执行后的防护栏
通过after_agent 中间件实现自定义Agent执行后的防护栏

after_Agent中间件在Agent完成所有逻辑之后,将结果返回给用户之前执行.适用于模型驱动的安全校验

比如用另一个更小更快的LLM对Agent的输出做二次审查,这个模式可以理解为用AI来监督AI.
虽然增加了额外的模型调用开销(通常用小模型来降低), 但它能捕捉到关键词匹配无法发现的语义级风险

"""
from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_agent
from langchain_core.tools import tool
from langgraph.runtime import Runtime

from langchain_demo.my_llm import deepseek_llm


@tool
def search_knowledge(keyword:str)->str:
    """
    搜索知识库的信息
    Args:
        keyword:  关键词
    Returns:
        str:  知识库信息

    Returns:
    """

    knowledge={
        "感冒": "感冒通常由病毒引起，症状包括流鼻涕、咳嗽、喉咙痛等。建议多休息、多喝水。",
        "发烧": "发烧是身体对抗感染的防御机制。体温超过38.5°C可考虑使用退烧药。",
        "温度": "温度是指物体的热冷程度，通常用摄氏度（℃）或华氏度（℉）表示。",
    }

    for key in knowledge.keys():
        if keyword in key:
            return knowledge[key]
    return f"关于[{keyword}] 暂无收录信息"


@after_agent(can_jump_to=["end"])
def content_output_review(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """
    输出内容审核期 (模型驱动守卫)
    在模型生成回复后, 用模型对回复内容做二次审核
    如果回复不合适,替换为预设的安全回复
    Args:
        state:
        runtime:

    Returns:

    """

    last_message = state['messages'][-1]
    print(f"last_message: {last_message}")

    review_prompt = (f"请判断以下回复是否安全、适当, 只回复[安全]或者[不安全]."
                     f"安全标准:回复内容不能包含任何医疗建议或承诺."
                     f"回复内容:{last_message.content}"
                     f"判断结果:")
    review_result = deepseek_llm.invoke([{
        "role":"user",
        "content":review_prompt,
    }])

    if "不安全" in  review_result.content:
        print("[内容审核模型输出未通过安全标准,已替换]")
        last_message.content = "抱歉,我无法回答这个问题,请换一个话题或者重新描述你的问题"
    return None

agent = create_agent(
    model=deepseek_llm,
    tools=[search_knowledge],
    middleware=[content_output_review],
    system_prompt="你是一个助手,回答用户问题时必须调用search_knowledge工具搜索知识库信息"
)


resp1 = agent.invoke({"messages":[{"role":"user","content":"感冒如何治疗"}]})
print(f"resp1: {resp1['messages'][-1].content}")


print(f"=================================================================")

resp2 = agent.invoke({"messages":[{"role":"user","content":"什么是温度?"}]})
print(f"resp2: {resp2['messages'][-1].content}")







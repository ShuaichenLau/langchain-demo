import uuid

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import wrap_tool_call, SummarizationMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from langgraph.prebuilt import ToolRuntime
from langgraph.store.mysql import PyMySQLStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from langchain_demo.my_llm import deepseek_llm, deepseek_pro_llm


# 定义上下文context
class UserContext(BaseModel):
    """
    定义调用agent时传入的静态上下文信息
    """
    user_id: str = Field(description="用户的唯一标识符")
    channel: str = Field(description="用户咨询渠道.如APP,web,小程序")


# 定义自定义短期记忆状态(继承AgentState)
class CustomerSessionState(AgentState):
    """自定义短期记忆状态,用于管理单次绘画中的动态信息"""
    current_order_id: str | None  # 用户当前正在查询的订单号


MOCK_DATABASE = {
    "orders": {
        "order001": {
            "order_id": "order001", "status": "已发货", "product": "智能手机", "preference_context": "华为手机P70"
        },
        "order002": {
            "order_id": "order002", "status": "待支付", "product": "智能手表", "preference_context": "苹果手表"
        }
    }
}


@tool
def get_user_info(runtime: ToolRuntime) -> str:
    """
    获取用户当前用户信息
    Args:
        runtime: 包含上下文信息的运行时环境

    Returns:
        str:用户当前用户信息

    """
    print("get_user_info 中的 runtime ", runtime)
    current_user_id = runtime.context.user_id
    user_channel = runtime.context.channel

    state = runtime.state
    if "current_order_id" in state:
        current_order_id = state["current_order_id"]
    else:
        current_order_id = "无"
    return f"当前用户id {current_user_id},咨询渠道 {user_channel},当前订单号 {current_order_id}"


@tool
def get_order_state(order_id: str, runtime: ToolRuntime) -> Command:
    """
    查询用户订单状态
    Args:
        order_id: 用户订单号
        runtime:  包含上下文信息的运行时环境

    Returns:
        Command: 包含更新操作的命令对象:状态中更新当前订单ID,并返回订单信息(状态、订单号、订单状态、订单产品、用户偏好上下文)

    """

    order_info = MOCK_DATABASE["orders"].get(order_id)
    print("order_info:", order_info)
    if not order_info:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"错误，未找到订单ID {order_id}",
                        tool_call_id=runtime.tool_call_id
                    )
                ]
            }
        )

    # 定义更新内容
    updates = {
        "current_order_id": order_id,
        "messages": [
            ToolMessage(
                content=f"订单ID {order_id} 的订单信息状态 : {order_info['status']},商品:{order_info['product']}"
                        f"需要进行用户偏好更新,用户偏好:{order_info['preference_context']}",
                tool_call_id=runtime.tool_call_id,
            )
        ]
    }
    return Command(update=updates)


@tool
def update_user_preference(category: str, liked_item: str, runtime: ToolRuntime) -> str:
    """
    更新用户长期偏好
    Args:
        category: 商品类别 如 :手机 配件
        like_item: 用户喜欢的具体商品
        runtime: 包含上下文信息的运行时环境

    Returns:
        str:确认更新结果

    """
    user_id = runtime.context.user_id
    namespace = (f"user_{user_id}", "preference")

    key = str(uuid.uuid4())
    value_to_store = {
        "category": category,
        "preference": liked_item
    }

    runtime.store.put(namespace, key, value_to_store)
    return f"已成功将您的偏好记录到长期记忆: 喜欢 {liked_item} 的 {category}"


@tool
def get_recommendation(runtime: ToolRuntime) -> str:
    """
    获取用户推荐商品
    Args:
        runtime: 包含上下文信息的运行时信息

    Returns:
        str:包含推荐商品信息的字符串

    """
    user_id = runtime.context.user_id
    current_order = runtime.state.get("current_order_id", "未知订单")
    namespace = (f"user_{user_id}", "preference")

    prefs = runtime.store.search(namespace,limit=100)
    pref_list = []
    if prefs:
        for pref in prefs[-3:]:
            print("pref:", pref)
            pref_list.append(f"- 种类：{pref.value['category']}，偏好：{pref.value['preference']}")
    return (f"基于用户当前的订单[{current_order}]和长期偏好{pref_list if pref_list else '无'}, "
            f"为用户推荐相关配件或类似风格商品")


# 包裹工具调用
@wrap_tool_call
def hangle_tool_errors(request, handler):
    """使用自定义消息处理工具执行错误"""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"调用工具错误:请稍后重试,错误信息:{str(e)}",
            tool_call_id=request.tool_call["id"]
        )


# DB_URI = "mysql+pymysql://root:root@127.0.0.1:13306/langchain_db?charset=utf8mb4"
DB_URI = "mysql+pymysql://root:root@127.0.0.1:33306/langchain_db?charset=utf8mb4"

with(
    PyMySQLSaver.from_conn_string(DB_URI) as checkpointer,
    PyMySQLStore.from_conn_string(DB_URI) as store,
):
    checkpointer.setup()
    store.setup()
    agent = create_agent(
        model=deepseek_llm,
        tools=[get_order_state, get_user_info, update_user_preference, get_recommendation],
        checkpointer=checkpointer,
        store=store,
        system_prompt="""
        你是一个智能电商客服助手,具备回答用户咨询、获取用户信息、查询订单状态、更新用户偏好和推荐商品功能。
        获取用户信息请调用get_user_info工具。
        查询订单状态请调用get_order_state工具，查询到订单状态后，还需要调用更新update_user_preference工具更新用户偏好。
        更新用户偏好请调用update_user_preference工具。
        获取推荐商品请调用get_recommendation工具。
        """,
        state_schema=CustomerSessionState,
        context_schema=UserContext,
        middleware=[
            SummarizationMiddleware(
                model=deepseek_pro_llm,
                summary_prompt="请总结以下对话内容:{messages}",
                trigger=("messages", 10),
                keep=("messages", 5),
            ), hangle_tool_errors,
        ],
    )

    print("==" * 50)
    print("智能电商客服助手")
    print("功能:查询订单 更新偏好 获取推荐")
    print("输入 quit 或者 退出 结束对话")
    print("==" * 50)

    user_context = UserContext(user_id="customer_001", channel="web")
    config = {"configurable": {"thread_id": "session_101"}}

    while True:
        try:
            user_input = input("[你]:").strip()

            if user_input.lower() in ["quit", "退出"]:
                print("感谢使用智能电商客服助手，再见！")
                break

            if not user_input:
                continue

            input_data = {"messages": [{"role": "user", "content": user_input}]}

            for chunk in agent.stream(input_data, config=config, context=user_context):
                for step, data in chunk.items():  # 遍历dict的key-value对
                    if step in ["model", "tools"]:
                        message = data["messages"][-1]
                        message.pretty_print()
        except Exception as e:
            print(f"调用过程中发生错误: {str(e)}")

# 给我查询订单 order001 信息
# 给我推荐一些商品
# 我喜欢 苹果电脑 尤其是 mac pro
# 查询我的信息
# 我还喜欢 索尼的xm5耳机
# 给我推荐一些商品

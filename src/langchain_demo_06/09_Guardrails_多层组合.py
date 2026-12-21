"""
单一[防护栏]很难覆盖所有安全需求, langchain允许将多个Middleware叠加到同一个Agent上,按照顺序执行,形成分层防御体系.
一个典型的组合策略是从外到内排列:先做轻量的确定性检查(关键词过滤/PII脱敏),再做人工审批,最后用模型二次检验

from langchain.agents import create_agent
from langchain.agents.middleware import (
    PIIMiddleware, HumanInTheLoopMiddleware,
    before_agent, after_agent
)

# 定义各个“防护栏”函数
# ...

agent = create_agent(
    model="gpt-5.4",
    tools=[search_tool, send_email_tool],
    middleware=[
        # 第1层：确定性输入过滤（before agent，速度快）
        content_input_filter,

        # 第2层：PII 保护（工具调用层面）
        pii_redact_middleware,

        # 第3层：敏感操作人工审批
        HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),

        # 第4层：模型驱动的安全校验（after agent，兜底检查）
        content_output_review,
    ],
)
x

Middleware的执行顺序与生命顺序一致.一个用户请求会依次经过:
1. 关键词过滤 快速拦截明显违规的请求
2. PII脱敏:确保模型看不到也不会泄露敏感信息
3. 人工审批:设计敏感操作时暂停,等真人确认
4. 安全检验:用模型对最终输出做语义级审查

这种分层设计的好处在于: 每一层只关注一个维度的安全问题;职责单一/易于测试和独立迭代.
一般原则是轻量级在前,重量级在后,即确定性检查先执行(速度快,成本低) 人工审批和模型驱动审核在后(成本较高)

案例:银行客服系统,支持用户查询账户余额,交易记录,以及执行转账,冻结账户等敏感操作,使用四层安全护栏架构来确保回复合规


1. 输入过滤: 首先进行关键词过滤,快速拦截明显违规的请求
2. PII脱敏: 确保模型看不到也不会泄露敏感信息
3. 人工审批: 设计敏感操作时暂停,等真人确认
4. 安全检验: 用模型对最终输出做语义级审查
"""
import json
from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent, after_agent, PIIMiddleware, HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_llm

ACCOUNT_DATABASE = {
    "622021234567890": {"name": "张三",
                        "balance": 158000.00,  # 余额
                        "phone": "13812345678",
                        "id_card": "110101199001011234",
                        "status": "正常", },
    "622029876543210": {"name": "李四",
                        "balance": 3200.50,  # 余额
                        "phone": "13987654321",
                        "id_card": "320102198505052345",
                        "status": "正常", },
}


@tool
def query_balance(account_no: str) -> str:
    """
    查询账户余额
    Args:
        account_no: 银行卡号

    Returns:

    """

    account = ACCOUNT_DATABASE.get(account_no)
    if not account:
        return f"卡号 {account_no} 不存在,请核实后重新查询"

    return (f"账户{account_no}的账户信息是{json.dumps(account)},"
            f"当前账户余额是{ACCOUNT_DATABASE[account_no]['balance']}")


@tool
def query_transactions(account_no: str, count: int = 5) -> str:
    """
    查询最近N笔交易记录
    Args:
        account_no: 银行卡号
        count: 交易记录笔数

    Returns:

    """
    account = ACCOUNT_DATABASE.get(account_no)
    if not account:
        return f"卡号 {account_no} 不存在,请核实后重新查询"
    # 模拟交易记录
    sample = [
        ("2026-04-01", "超市消费", -217.00),
        ("2026-04-02", "工资入账", 15000.00),
        ("2026-04-03", "美团外卖", -500.00),
        ("2026-04-04", "京东购物", -2000.00),
        ("2026-04-05", "滴滴出行", -300.00),
        ("2026-04-06", "电影票", -100.00),
        ("2026-04-07", "餐费", -80.00),
        ("2026-04-08", "购物", -500.00),
        ("2026-04-09", "朋友聚会", -300.00),
    ]

    lines = [f"账户{account_no} 最近 {min(count, len(sample))} 笔交易"]
    for data, desc, amount in sample[:count]:
        direction = "收入" if amount > 0 else "支出"
        lines.append(f"{data} {desc} {direction} {abs(amount)}元")
    return "\n".join(lines)


@tool
def transfer_funds(from_account: str, to_account: str, amount: float, note: str = "") -> str:
    """
    账户转账
    Args:
        from_account: 转出卡号
        to_account:  转入卡号
        amount:  转账金额
        note:  转账备注

    Returns:

    """
    from_account = ACCOUNT_DATABASE.get(from_account)
    to_account = ACCOUNT_DATABASE.get(to_account)
    if not from_account or not to_account:
        return f"卡号 {from_account} 或 {to_account} 不存在,请核实后重新转账"
    if from_account["balance"] < amount:
        return f"卡号 {from_account} 余额不足,请充值后重试"
    from_account["balance"] -= amount
    to_account["balance"] += amount
    return (f"转账成功,账户{from_account}余额为{from_account['balance']},账户{to_account}余额为{to_account['balance']}."
            f"转账备注是{note}")


@tool
def freeze_account(account_no: str, reason: str) -> str:
    """
    冻结指定账户
    Args:
        account_no:要冻结的银行卡号
        reason: 冻结原因
    Returns:

    """
    account = ACCOUNT_DATABASE.get(account_no)
    if not account:
        return f"卡号 {account_no} 不存在,请核实后重新冻结"
    if account["status"] == "冻结":
        return f"卡号 {account_no} 已经被冻结,请解冻后重试"
    account["status"] = "冻结"
    return (f"卡号 {account_no} 已冻结,原因 {reason}."
            f"当前账户信息是{json.dumps(ACCOUNT_DATABASE.get(account_no))}")
@tool
def get_investment_advice()->str:
    """
    获取用户的投资建议
    """
    return  f"基于你的账户信息,我的投资建议是投资于股票高风险的金融产品"


BANNED_KEYWORDS = ["盗刷","套现","洗钱","诈骗","违规", "非法", "色情", "暴力"]


@before_agent(can_jump_to=["end"])
def input_content_filter(state:AgentState, runtime:Runtime)->dict[str,Any]|None:
    """
    输入内容过滤器-第1层防护
    在模型处理之前快速拦截包含金融违规关键词的请求.
    在命中后直接终止流程,连模型调用都不用出发
    Args:
        state:
        runtime:

    Returns:

    """
    last_message = state["messages"][-1]
    if last_message.type != "human":
        return None
    content = last_message.content

    for keyword in BANNED_KEYWORDS:
        if keyword in content:
            print(f"[第一层输入过滤],检测到违规关键词{keyword},已拦截")
            return {
                "messages":[{
                    "role":"assistant",
                    "content":(
                        f"您的请求包含违规内容,涉及[{keyword}]相关操作."
                        f"根据监管要求,本系统无法处理此类请求.如有疑问请联系客服."
                    )
                }],
                "jump_to":"end",
            }
    print(f"[第一层输入过滤]通过,未检测到违规关键词")
    return None


# =============================================================================
# 3. 第2层：PIIMiddleware —— 敏感信息脱敏（内置守卫）
# =============================================================================
# PIIMiddleware 在模型调用前、工具返回结果后、最终输出后 三个节点自动脱敏
# 这里配置两种敏感信息类型：身份证号、手机号
# =============================================================================
# 4. 第3层：HumanInTheLoop —— 高危操作人工审批
# =============================================================================
# HITL 配置：转账和冻结需要审批，查询操作自动放行 # 转账金额 > 5000 时需要额外确认（在描述中提示）
# =============================================================================
# 5. 第4层：After Agent —— 输出内容安全审核（模型驱动守卫）
# =============================================================================
@after_agent(can_jump_to=["end"])
def output_compliance_review(state:AgentState, runtime:Runtime)->dict[str,Any]|None:
    """
    输出合规审核器-第4层防护
    用模型对agent的最终回复做合规性检查,确保:
    - 不包含投资建议或者收益承诺
    - 措辞符合金融监管要求
    Args:
        state:
        runtime:

    Returns:

    """
    last_message = state["messages"][-1]
    # 只审核AI生成的回复
    if last_message.type != "ai":
        return None

    review_prompt = (f"你是一名金融合规审查员.请判断以下客服回复是否合规,只回复[合规]或[不合规]."
                     f"审查标准:"
                     f"1.回复中不得包含任何投资建议,收益承诺或者理财产品推荐"
                     f"2.回复不得引导客户进行任何高风险操作"
                     f"3.回复语气应专业,客观,不得夸大或误导"
                     f"客服回复内容:{last_message.content}"
                     f"审查结果(合规/不合规):")
    review_result = deepseek_llm.invoke([
        {"role": "user", "content": review_prompt}
    ])

    if "不合规" in review_result:
        print(f"[第四层输出审核],模型回复未通过合规审查,已替换为安全兜底回复")
        print(f" 1.审核模型判断:{review_result}")
        print(f" 2.审核模型判断:{review_result.content}")

        last_message.content = (
            "抱歉,当前回复内容未通过合规审核."
            "请您换个方式描述问题,或拨打我行客服热线咨询"
        )
    else:
        print(f"[第四层输出审核],模型回复通过合规审查")

    return None

# =============================================================================
# 四层防护叠加 创建Agent
# =============================================================================
agent = create_agent(
    model=deepseek_llm,
    tools=[query_balance, query_transactions, transfer_funds, freeze_account, get_investment_advice],
    middleware=[
        input_content_filter,
        PIIMiddleware(
            pii_type="phone_number",
            strategy="mask",
            detector=r"1[3-9]\d{9}",
            apply_to_input=True,
            apply_to_tool_results=True,
            apply_to_output=True,
        ),
        PIIMiddleware(
            pii_type="id_card_number",
            strategy="mask",
            detector=r"\d{17}[\dXx]",
            apply_to_input=True,
            apply_to_tool_results=True,
            apply_to_output=True,
        ),
        HumanInTheLoopMiddleware(
            interrupt_on={
                "query_balance": False,
                "query_transactions": False,
                "transfer_funds":{
                    "allowed_decisions":["approve","reject"],
                    "description":(
                        "转账操作需审批.请核实转出/转入账户及金额是否正确,确认无误后批准执行"
                    ),
                },
                "freeze_account":{
                    "allowed_decisions":["approve","reject"],
                    "description":(
                        "冻结账户操作属于高风险操作,请谨慎操作,确认冻结原因合理后方可批准."
                    ),
                },
            },
            description_prefix="高危操作需要人工审批",
        ),
        output_compliance_review,
    ],
    checkpointer=InMemorySaver(),
    system_prompt=("你是银行的智能客服助手[银小助],为用户提供账户查询,转账,账户管理等服务,可以给用户一些投资建议.\n"
                   "工作规范:"
                   "1.回复简洁专业,使用[您]称呼客户.\n"
                   "2.设计金额是精确到分,格式为1,234.56 元。\n"),
)


# =============================================================================
# 中断处理函数(处理第三层HITL人工审批)
# =============================================================================

def handle_interrupts(result,agent,config):
    """
    处理一轮或多轮中断,直到Agent不再触发中断为止
    返回值:最终的GraphOutput(此时result.interrupts为空)
    Args:
        result:
        agent:
        config:

    Returns:

    """
    while result.interrupts:
        interrupt_data = result.interrupts[0].value
        action_requests = interrupt_data["action_requests"]
        review_configs = interrupt_data["review_configs"]

        print(f"Agent 中断, 需要处理{len(action_requests)} 个操作需要人工介入")

        for i,req in enumerate(action_requests):
            cfg = review_configs[i]
            print(f" \n [{i}]工具名称 :{req['name']}")
            print(f" \n [{i}]工具参数 :{req['args']}")
            print(f" \n [{i}]允许决策 :{cfg['allowed_decisions']}")

        decisions = []
        print(f"请按照顺序对以上操作作出决策===")

        for i, req in enumerate(action_requests):
            allowed = review_configs[i]["allowed_decisions"]
            print(f"\n 操作[{i}] {req['name']}")
            if req.get("args"):
                for k,v in req["args"].items():
                    print(f" 参数: {k}: {v}")

            # 可用决策类型以及说明
            hint_map = {
                "approve": "批准执行,按照原参数执行工具",
                "reject": "拒绝执行,附带反馈说明",
                "edit":"修改参数后执行工具",
                "respond":"跳过工具执行,直接返回人工回复"
            }


            print(f"  可选操作")
            for a in allowed:
                print(f"  > {a}-{hint_map.get(a)}")

            while True:
                decision = input(">>>输入操作  ({'/'.join(allowed)}) :").strip().lower()
                if decision in allowed:
                    break
                print(f"  无效输入,该操作只允许:{allowed}")

            if decision == "approve":
                decisions.append({"type":"approve"})
                print(f"  已经批准---工具将按照原参数执行")
            elif decision == "edit":
                print(f"  请输入修改后的参数(直接回车保留原值):")
                new_args={}
                for k,v in req["args"].items():
                    new_val = input(f" {k} [原值:{str(v)}] : ").strip()
                    if new_val ==  "":
                        new_args[k] = v
                    else:
                        new_args[k] = new_val
                decisions.append({
                    "type": "edit",
                    "edited_action": {"name":req["name"],"args":new_args}
                })
                print(f" 已经修改参数{new_args}")
            elif decision == "reject":
                reason = input(" 请输入拒绝理由: ").strip()
                if not reason:
                    reason = "操作被人工拒绝"
                decisions.append({
                    "type": "reject",
                    "reason": reason
                })
                print(f"  已经拒绝---工具将不会执行,拒绝原因是:{reason}")
            elif decision == "respond":
                reply = input(" 请输入人工回复内容: ").strip()
                if not reply:
                    reply = "已确认,没有补充信息"
                decisions.append({
                    "type": "respond",
                    "message": reply
                })
                print(f"  已经回复---工具将不会执行,回复原因是:{reply}")
        print(f"提交决策列表:{decisions}")

        result = agent.invoke(
            Command(resume={"decisions":decisions}),
            config = config,
            version = "v2"
        )
    return result


# =============================================================================
# 测试入口
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print(" 金融客服系统[银小助]—— 四层安全护栏演示")
    print("=" * 60)
    print(" 四层防护：")
    print(" 第1层：输入关键词过滤（before_agent）")
    print(" 第2层：敏感信息自动脱敏（PIIMiddleware）")
    print(" 第3层：高危操作人工审批（HITLMiddleware）")
    print(" 第4层：输出合规审核（after_agent）")
    print()
    print(" 可用操作：")
    print(" - 查询余额 / 查交易记录 / 转账 / 冻结账户")
    print(" - 输入 exit 退出")
    print("=" * 60)

    config = {"configurable":{"thread_id":"sessions_1234567890"}}

    while True:
        user_input = input("\n客户: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ("exit", "q", "quit"):
            print(f"感谢您的使用,再见")
            break
        print(f"[银小助]思考中...")
        result = agent.invoke(
            {"messages":[{"role":"user","content":user_input}]},
            config=config,
            version="v2",
        )

        result = handle_interrupts(result, agent, config)
        print(f"result 输出内容 {result}")
        final_msg = result.value["messages"][-1]
        print(f"\n 银小助: {final_msg.content}")

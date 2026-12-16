"""
构建了一个智能文件管理助手，涵盖 HumanInTheLoopMiddleware 的全部四种决策类型（approve / edit / reject / respond），以及多工具同时中断场景。

涉及工具：
read_file：读取文件，HITL配置为False（无需审批）。
write_file：写入文件，HITL配置为approve / edit / reject 。
delete_file：删除文件，HITL配置为approve / reject。
ask_user ：用户输入，HITL配置为respond，直接人工回复。
整体交互流程如下：

控制台输入自然语言指令
Agent根据指令调用工具
触发中断→展示待审批操作及允许的决策类型
逐个做出决策→Agent恢复执行
若仍有中断→重复步骤 3~4
Agent输出最终回复，等待下一轮输入
输入'exit'/'quit'/'q'退出

"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_pro_llm

VIRTUAL_FS = {
    "readme.txt": "欢迎使用文件管理系统 v1.0\n作者:张三",
    "config_json": {"debug": True, "max_connection": 100},
    "data.csv": "name,age,city\n张三,18,北京\n李四,20,上海\n王五,22,广州"
}


def show_file_list() -> str:
    """
    返回当前文件列表
    """
    if not VIRTUAL_FS:
        return "当前文件系统为空"
    else:
        lines = []
        for file_name, content in VIRTUAL_FS.items():
            lines.append(f"文件: {file_name}: 有{len(content)}字符")
        return "\n".join(lines)


@tool
def list_files() -> str:
    """
    列出当前目录中的所有文件
    Returns:

    """
    return show_file_list()


@tool
def read_file(file_path: str) -> str:
    """
    读取指定文件的内容
    Args:
        file_path: 文件的路径 如"readme.txt"

    Returns:
        文件内容

    """
    print(f"读取文件:{file_path}")
    content = VIRTUAL_FS.get(file_path)
    if content is None:
        return f"文件 {file_path} 不存在"
    else:
        return f"文件 {file_path} 内容如下:\n{content}"


@tool
def write_file(file_path: str, content: str) -> str:
    """
    向指定文件写入内容
    Args:
        file_path: 文件的路径 如"readme.txt"
        content: 要写入的内容

    Returns:
        返回写入结果

    """
    is_new = file_path not in VIRTUAL_FS
    print(f"写入文件:{file_path}")
    VIRTUAL_FS[file_path] = content
    action = "创建" if is_new else "修改"
    return f"文件 {file_path} 已{action}, 字符{len(content)}"


@tool
def delete_file(file_path: str) -> str:
    """
    永久删除指定文件
    Args:
        file_path: 文件的路径 如"readme.txt"

    Returns:
        删除结果
    """
    print(f"删除文件:{file_path}")
    if file_path not in VIRTUAL_FS:
        return f"[错误] 文件{file_path}不存在,无法删除\n 当前目录中的文件是: {show_file_list()}"
    else:
        remove_content = VIRTUAL_FS.pop(file_path)
        return f"文件 {file_path} 已经删除, 源文件 {len(remove_content)}"


@tool
def ask_user(question: str) -> str:
    """向用户确认信息或征求意见。
    注意：函数体不会被执行——本工具在 interrupt_on 中只允许 respond 决策，
    人工回复会由 HumanInTheLoopMiddleware 直接作为工具结果返回。
    """
    raise RuntimeError("ask_user 是占位工具，不应被直接执行；请检查 interrupt_on 配置")

agent = create_agent(
    model=deepseek_pro_llm,
    tools=[write_file, read_file, delete_file, ask_user, list_files],
    checkpointer=InMemorySaver(),
    system_prompt=("你是智能文件管理助手, 需要时可以调用工具来完成任务. 你具备如下功能:"
                   "1. 调用工具读取文件内容"
                   "2. 调用工具写入文件内容"
                   "3. 调用工具删除文件"
                   "4. 查询当前文件列表"
                   "5. 当有问题需要用户确认时候,请调用ask_user工具询问用户来确认"),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_file": False,
                "write_file": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "文件写入操作: 可修改文件名或内容后再执行"
                },
                "delete_file": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "文件删除操作: 请确认是否永久删除此文件"
                },
                "ask_user": {
                    "allowed_decisions": ["respond"],
                    "description": "向用户确认信息: 请直接输入你的回复内容"
                },
            },
            description_prefix="需要人工介入,确认是否继续",
        )
    ]
)

"""
4.中断处理函数-核心:对所有决策类型的统一处理
"""
def handle_interrupts(result, agent, config):
    """
    处理一轮或多轮中断, 直到agent不再触发中断为止
    Args:
        result:
        agent:
        config:

    Returns:
        最终的GraphOutput (此时 result.interrupts为空)
    """
    while result.interrupts:
        interrupt_data = result.interrupts[0].value
        action_requests = interrupt_data["action_requests"]
        review_configs = interrupt_data["review_configs"]
        print(f"\n{'==' * 60}")
        print(f"Agent中断 == {len(action_requests)} 个操作需要人工介入")
        print(f"\n{'==' * 60}")

        for i, req in enumerate(action_requests):
            cfg = review_configs[i]
            print(f"\n [{i}]工具名称 : {req['name']}")
            print(f"\n [{i}]参数 : {req['args']}")
            print(f"\n [{i}]允许决策 : {cfg['allowed_decisions']}")

        decisions = []
        print(f"\n {'.' * 40}")
        print(f"请按照顺序对以上操作作出决策")
        print(f"\n {'.' * 40}")

        for i, req in enumerate(action_requests):
            allowed = review_configs[i]["allowed_decisions"]

            print(f"\n 操作 [{i}] {req['name']}")
            if req.get("args"):
                for k, v in req["args"].items():
                    print(f"  参数 {k}: {v}")

            hint_map = {
                "approve": "批准,按照原参数执行此操作",
                "edit": "修改操作参数后再执行",
                "reject": "拒绝执行此操作,且附带反馈说明",
                "respond": "跳过工具执行,直接返回人工回复"
            }

            print(f"\n 操作 [{i}] 允许的决策:")
            for a in allowed:
                print(f"  {a}: {hint_map.get(a)}")

            while True:
                decision = input(f" >>> 输入操作 ({'/'.join(allowed)})").strip()
                if decision in allowed:
                    break
                print(f"无效决策，该操作只允许: {allowed}")

            if decision.lower() == "approve":
                decisions.append({"type": "approve"})
                print(f"  已批准操作 [{i}] {req['name']}")

            elif decision.lower() == "edit":
                new_args = dict(req["args"])  # 先拷贝原参数，回车即保留
                print("请输入修改后的参数（直接回车保留原值）")
                for k, v in req["args"].items():
                    nv = input(f"  {k} (当前={v!r}): ").strip()
                    if nv:
                        new_args[k] = nv
                decisions.append({  # 注意：这一行末尾不要加逗号
                    "type": "edit",
                    "edited_action": {"name": req["name"], "args": new_args},
                })
                print(f"  已修改操作 [{i}] {req['name']} → {new_args}")

            elif decision.lower() == "reject":
                reason = input("请输入拒绝理由: ")
                if not reason:
                    reason = "未提供拒绝理由, 操作被人工拒绝"

                decisions.append({"type": "reject", "message": reason})
                print(f" 已拒绝操作 [{i}] {req['name']}")
            elif decision.lower() == "respond":
                reply = input("请输入人工回复: ")
                if not reply:
                    reply = "已经确认, 没有补充信息"
                decisions.append({"type": "respond", "message": reply})
                print(f" 已回复操作 [{i}] {req['name']}")

        print(f"\n {'-' * 60}")
        print(f"提交决策列表 :{decisions}")
        print(f"\n {'-' * 60}")

        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2"
        )
    return result


# ==================================
# 主交互循环
# ==================================


def main():
    print("===" * 20)
    print("智能文件管理助手----综合使用HITL四种决策类型")
    print("===" * 20)
    print("命令说明:  ")
    print("    1.可以用自然语言对话模拟读写文件,删除文件")
    print("    2.输入ls/list/dir 查看当前文件列表")
    print("    3.输入 exit/quit/q 退出")

    config = {"configurable": {"thread_id": "session_011"}}

    while True:
        user_input = input("\n 你:").strip().lower()
        if not user_input:
            continue

        if user_input in("exit","byebye","q","quit"):
            print("再见!!!")
            break

        if user_input in ("ls","list","dir"):
            print(f"当前文件 \n{show_file_list()}")
            continue

        print(f" agent思考中")

        result = agent.invoke(
            {"messages":[{"role":"user","content":user_input}]},
            config=config,
            version="v2"
        )

        result = handle_interrupts(result,agent,config)

        final_msg = result.value["messages"][-1]
        print(f"\nAgent回复: {final_msg.content}")


if __name__ == '__main__':
    main()

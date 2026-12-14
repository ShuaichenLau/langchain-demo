"""
智能文件管理助手 —— 覆盖 HumanInTheLoopMiddleware 全部四种决策类型
（approve / edit / reject / respond），以及多工具同时中断场景。

涉及工具：
    read_file   : HITL 配置为 False（无需审批）
    write_file  : approve / edit / reject
    delete_file : approve / reject
    ask_user    : respond（占位工具，函数体不会执行）
    list_files  : False（无需审批）

交互流程：
    控制台输入自然语言指令
      → Agent 调用工具
      → 触发中断：展示待审批操作 + 允许的决策类型
      → 逐个做出决策（只有一种可选时自动选中，不再人工敲类型）
      → 恢复执行
      → 若仍有中断，重复上一轮
      → 输出最终回复，等待下一轮输入
    输入 exit/quit/q/byebye 退出
"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain_demo.my_llm import deepseek_pro_llm

# =====================================================================
# 0. 虚拟文件系统与工具
# =====================================================================

VIRTUAL_FS = {
    "readme.txt": "欢迎使用文件管理系统 v1.0\n作者:张三",
    "config_json": {"debug": True, "max_connection": 100},   # 注意：疑似应为 config.json
    "data.csv": "name,age,city\n张三,18,北京\n李四,20,上海\n王五,22,广州",
}


def show_file_list() -> str:
    """返回当前文件列表（按内容类型给出可读的规模描述）"""
    if not VIRTUAL_FS:
        return "当前文件系统为空"
    lines = []
    for file_name, content in VIRTUAL_FS.items():
        if isinstance(content, dict):
            size = f"{len(content)} 个键"          # dict 不能按"字符"算
        else:
            size = f"{len(str(content))} 字符"
        lines.append(f"  文件: {file_name} ({size})")
    return "\n".join(lines)


@tool
def list_files() -> str:
    """列出当前目录中的所有文件"""
    return show_file_list()


@tool
def read_file(file_path: str) -> str:
    """读取指定文件的内容

    Args:
        file_path: 文件的路径 如"readme.txt"

    Returns:
        文件内容
    """
    print(f"读取文件:{file_path}")
    content = VIRTUAL_FS.get(file_path)
    if content is None:
        return f"文件 {file_path} 不存在"
    return f"文件 {file_path} 内容如下:\n{content}"


@tool
def write_file(file_path: str, content: str) -> str:
    """向指定文件写入内容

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
    """永久删除指定文件

    Args:
        file_path: 文件的路径 如"readme.txt"

    Returns:
        删除结果
    """
    print(f"删除文件:{file_path}")
    if file_path not in VIRTUAL_FS:
        return (f"[错误] 文件{file_path}不存在,无法删除\n"
                f" 当前目录中的文件是:\n{show_file_list()}")
    remove_content = VIRTUAL_FS.pop(file_path)
    return f"文件 {file_path} 已删除（原内容 {len(str(remove_content))} 字符）"


@tool
def ask_user(question: str) -> str:
    """向用户确认信息或征求意见。

    注意：函数体不会被执行 —— 本工具在 interrupt_on 中只允许 respond 决策，
    人工回复会由 HumanInTheLoopMiddleware 直接作为工具结果返回。
    """
    raise RuntimeError("ask_user 是占位工具，不应被直接执行；请检查 interrupt_on 配置")


# =====================================================================
# 1. Agent 组装
# =====================================================================

agent = create_agent(
    model=deepseek_pro_llm,
    tools=[write_file, read_file, delete_file, ask_user, list_files],
    checkpointer=InMemorySaver(),
    system_prompt=(
        "你是智能文件管理助手, 需要时可以调用工具来完成任务. 你具备如下功能:"
        "1. 调用工具读取文件内容"
        "2. 调用工具写入文件内容"
        "3. 调用工具删除文件"
        "4. 查询当前文件列表"
        "5. 当有问题需要用户确认时候,请调用ask_user工具询问用户来确认"
    ),
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "read_file": False,
                "list_files": False,          # 显式声明，避免"默认不中断"靠猜
                "write_file": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "文件写入操作: 可修改文件名或内容后再执行",
                },
                "delete_file": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "文件删除操作: 请确认是否永久删除此文件",
                },
                "ask_user": {
                    "allowed_decisions": ["respond"],
                    "description": "向用户确认信息: 请直接输入你的回复内容",
                },
            },
            description_prefix="需要人工介入,确认是否继续",
        )
    ],
)

# =====================================================================
# 2. 决策提示文案
# =====================================================================

DECISION_HINTS = {
    "approve": "批准，按原参数执行工具",
    "edit": "修改参数后执行工具",
    "reject": "拒绝执行，附带反馈说明",
    "respond": "跳过工具执行，直接返回人工回复",
}


def safe_input(prompt: str) -> str:
    """统一输入入口：Ctrl+C / Ctrl+D 时干净退出，不抛堆栈"""
    try:
        return input(prompt)
    except (KeyboardInterrupt, EOFError):
        print("\n[已取消] 收到中断信号，退出程序。")
        raise SystemExit(0)


# =====================================================================
# 3. 中断处理：选类型 → 采集内容（拆分后单类型可自动跳过）
# =====================================================================

def choose_decision(allowed: list[str]) -> str:
    """选定决策类型。只有一种可选时自动选中，不再让人白敲一次。"""
    if not allowed:
        raise ValueError("review_configs 中的 allowed_decisions 为空，无法继续")

    if len(allowed) == 1:
        d = allowed[0]
        print(f"      该操作仅允许一种决策，自动选择「{d}」— {DECISION_HINTS.get(d, '')}")
        return d

    print("      可选操作：")
    for a in allowed:
        print(f"        > {a} — {DECISION_HINTS.get(a, '自定义决策')}")

    while True:
        raw = safe_input(f"      >>> 输入操作 ({'/'.join(allowed)}): ").strip().lower()
        if raw in allowed:
            return raw
        print(f"      无效决策，该操作只允许: {allowed}")


def collect_decision(d: str, req: dict) -> dict:
    """根据已选定的决策类型采集业务内容，返回规范决策字典。

    这一步与"选项数量"无关：respond 要回复内容、reject 要理由、edit 要新参数。
    """
    if d == "approve":
        print("      已批准 —— 工具将按原参数执行")
        return {"type": "approve"}

    if d == "edit":
        new_args = dict(req["args"])           # 先拷贝原参数，回车即保留
        print("      请输入修改后的参数（直接回车保留原值）")
        for k, v in req["args"].items():
            nv = safe_input(f"        {k} (当前={v!r}): ").strip()
            if nv:
                new_args[k] = nv
        print(f"      已修改参数 → {new_args}")
        return {
            "type": "edit",
            "edited_action": {"name": req["name"], "args": new_args},
        }

    if d == "reject":
        reason = safe_input("      请输入拒绝理由: ").strip() or "未提供拒绝理由，操作被人工拒绝"
        print(f"      已拒绝 —— 理由: {reason}")
        return {"type": "reject", "message": reason}

    if d == "respond":
        reply = safe_input("      请输入回复内容: ").strip() or "已经确认，没有补充信息"
        print(f"      已回复: {reply}")
        return {"type": "respond", "message": reply}

    raise ValueError(f"未知决策类型: {d}")      # 防御：宁可炸也不要漏决策


def handle_interrupts(result, agent, config):
    """处理一轮或多轮中断，直到 agent 不再触发中断"""
    while result.interrupts:
        interrupt_data = result.interrupts[0].value
        action_requests = interrupt_data["action_requests"]
        review_configs = interrupt_data["review_configs"]

        print(f"\n{'─' * 60}")
        print(f" Agent中断 —— {len(action_requests)} 个操作需要人工介入")
        print(f"{'─' * 60}")

        # ① 统一展示（只展示，不交互）
        for i, req in enumerate(action_requests):
            print(f"\n  [{i}] 工具名称 : {req['name']}")
            print(f"      描述     : {req.get('description', '')}")
            if req.get("args"):
                for k, v in req["args"].items():
                    print(f"      参数     : {k} = {v}")
            print(f"      允许决策 : {review_configs[i]['allowed_decisions']}")

        # ② 逐个采集决策（顺序必须与 action_requests 严格一致）
        print(f"\n{'·' * 40}")
        print(" 请按顺序对以上操作做出决策：")
        print(f"{'·' * 40}")

        decisions = []
        for i, req in enumerate(action_requests):
            allowed = review_configs[i]["allowed_decisions"]
            print(f"\n 操作 [{i}] {req['name']}")
            d = choose_decision(allowed)        # ← 单一类型在这里被自动选中
            decisions.append(collect_decision(d, req))

        print(f"\n{'─' * 60}")
        print(f" 提交决策列表: {decisions}")
        print(f"{'─' * 60}")

        assert len(decisions) == len(action_requests), \
            f"决策数 {len(decisions)} 与挂起工具数 {len(action_requests)} 不一致"

        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2",
        )
    return result


# =====================================================================
# 4. 主交互循环
# =====================================================================

def main():
    print("=" * 60)
    print("智能文件管理助手 —— 综合使用 HITL 四种决策类型")
    print("=" * 60)
    print("命令说明：")
    print("    1. 可以用自然语言对话模拟读写文件、删除文件")
    print("    2. 输入 ls / list / dir 查看当前文件列表")
    print("    3. 输入 exit / quit / q / byebye 退出")

    config = {"configurable": {"thread_id": "session_011"}}

    while True:
        raw = safe_input("\n 你: ").strip()
        if not raw:
            continue

        cmd = raw.lower()                     # 仅命令判断用小写，正文保留原样

        if cmd in ("exit", "quit", "q", "byebye"):
            print("再见!!!")
            break

        if cmd in ("ls", "list", "dir"):
            print(f"当前文件:\n{show_file_list()}")
            continue

        print(" agent思考中…")

        result = agent.invoke(
            {"messages": [{"role": "user", "content": raw}]},   # ← 不再 lower()
            config=config,
            version="v2",
        )

        result = handle_interrupts(result, agent, config)

        final_msg = result.value["messages"][-1]
        print(f"\nAgent回复: {final_msg.content}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[已取消] 收到中断信号，退出程序。")
from dataclasses import dataclass

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

@dataclass
class Context:
    user_name: str
    file_path: str=""  # 要加载的文件路径,为空表示不加载任何文件

# 一个工具，展示三种数据源的读写
@tool
def my_tool(
    runtime: ToolRuntime[Context],
) -> Command:
    """演示：在单个工具中同时访问 Runtime Context、State 和 Store。"""

    # ① 读取 Runtime Context —— 静态配置，调用时注入
    user_id = runtime.context.user_id            # 读
    db = runtime.context.db_connection           # 读
    # context 是只读的，不能写

    # ② 读取/写入 State —— 短期记忆，会话内有效
    previous_action = runtime.state.get("last_action", "无")  # 读
    # 通过 Command 写入 State
    return Command(update={
        "last_action": f"用户 {user_id} 在 {db} 上执行了操作",  # 写
        "notification_flag": True,                              # 写
    })

    # ③ 读取/写入 Store —— 长期记忆，跨会话持久化
    if runtime.store:
        old = runtime.store.get(("user_prefs",), user_id)       # 读
        runtime.store.put(("user_prefs",), user_id, {"lang": "zh"})  # 写


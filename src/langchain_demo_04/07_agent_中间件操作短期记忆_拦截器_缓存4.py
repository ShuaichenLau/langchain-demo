from typing import Annotated

from langchain.agents import AgentState
from langchain.agents.middleware import wrap_tool_call
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState


class CustomState(AgentState):
    tool_call_count: int
    weather_cache: dict[str, str]         # {"北京": "晴朗，25度"}


@tool
def get_weather(
    city: str,
    state: Annotated[dict, InjectedState],
) -> str:
    """获取指定城市的天气情况。

    Args:
        city: 要查询天气的城市名称
    """
    city = (city or "").strip()
    cache = state.get("weather_cache") or {}
    if city in cache:
        return f"{city}的天气情况是{cache[city]}（🟢 缓存命中）"
    return f"{city}的天气情况是晴朗的，温度适宜，适合外出。"


# ⚠️ 关键：InjectedState 是只读的，要把结果写回 state 得用中间件
@wrap_tool_call
def persist_weather_cache(request, handler):
    result = handler(request)
    if request.tool_call.get("name") != "get_weather":
        return result
    content = getattr(result, "content", "") or ""
    if "缓存命中" in content or "失败" in content:
        return result

    # 从工具返回值解析（约定文案）—— 真实项目建议工具返回 JSON
    city = (request.tool_call.get("args") or {}).get("city", "").strip()
    # 从 "XX的天气情况是YYY" 里取 YYY
    if "的天气情况是" in content:
        value = content.split("的天气情况是", 1)[1].rstrip("。")
        # 通过 runtime 修改 state 需要用 Command
        # 这里简化：返回一个可被 recognize 的标记，再用 before_model 兜
        pass
    return result


# ⚠️ 这里有个真实的复杂度：LangGraph 里工具不能直接改 state，得用 Command(update={...}) 返回，或者靠中间件 wrap_tool_call 拦截后由下一个 before_model 扫 messages 重建缓存。
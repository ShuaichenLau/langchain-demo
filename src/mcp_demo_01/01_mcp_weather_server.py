from fastmcp import FastMCP

mcp = FastMCP("weather_server")

WEATHER_DATA={
    "北京":"20度,晴朗的天气",
    "上海":"25度,多云",
    "广州":"22度,阴天",
    "深圳":"24度,晴朗的天气",
    "杭州":"21度,多云",
}
@mcp.tool
def get_weather(city: str) -> str:
    """
    获取当前城市的天气情况
    :param city:
    :return:
    """
    return WEATHER_DATA.get(city, f"未找到{city}城市的天气信息")


if __name__ == '__main__':
    mcp.run(
        transport="streamable-http",
        port=8000,
        host="127.0.0.1",
        log_level="DEBUG",
        path="/mcp/weather_server"
    )
    # 等同于 mcp.run(transport="http")

from fastmcp import FastMCP

mcp = FastMCP("Math")

@mcp.tool
def add(a:int, b:int)->int:
    """将两个数字相加之和
    """
    return a + b

@mcp.tool
def multiply(a:int, b:int)->int:
    """将两个数字相乘之积
    """
    return a * b

@mcp.tool
def subtract(a:int, b:int)->int:
    """将两个数字相减之余数
    """
    return a - b


if __name__ == '__main__':
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=18001,
        log_level="DEBUG",
    )

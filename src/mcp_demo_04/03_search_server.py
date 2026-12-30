"""
读取store/store中的用户偏好

场景:用户搜索商品时,希望agent根据用户偏好语言和地域自动调整搜索行为,
这些偏好存在Langchain Store中(跨会话持久化), 拦截器在工具调用前从store读取并注入到请求参数
"""


from fastmcp import FastMCP

mcp = FastMCP("productSearch")

# 美元是$  人民币支付符号是¥
PRODUCTS={
    "耳机":{"zh":"无线蓝牙耳机,降噪款. ¥299","en":"Wireless Bluetooth Earbuds, Noise-Cancelling Model. $49"},
    "手机":{"zh":"5G智能手机,iPhone18PRO. ¥19999","en":"5G Smartphone, IPhone 18 PRO. $599"},
    "显示器":{"zh":"27英寸FHD显示器, Dell U2720H. ¥2999","en":"27-inch FHD Display, Dell U2720H. $599"},
    "电脑":{"zh":"高性能笔记本电脑,MacBookPro. ¥29999","en":"High-Performance Laptop Computer, MacBook Pro. $599"},
    "相机":{"zh":"无反相机, Canon EOS R5. ¥39999","en":"Mirrorless Camera, Canon EOS R5. $799"},
}

@mcp.tool
async def search_product(
    keyword: str,
    language: str = "zh",
    region: str = "CN",
    limit: int = 10,
)->str:
    results = []
    for name,texts in PRODUCTS.items():
        if keyword in name:
            desc = texts.get(language, "zh")
            results.append(f"--{desc}({region}区)")

    if not results:
        return f"未找到与'{keyword}'相关的商品"
    results_text = "\n".join(results[:limit])
    return f"找到{len(results)}个商品,(显示前{limit}个:\n {results_text})"


if __name__ == '__main__':
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=18082,
    )

import inspect
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version

for pkg in ("langgraph", "langchain", "langchain-core", "langgraph-checkpoint", "langgraph-checkpoint-mysql"):
    try:
        print(f"{pkg:32s} {version(pkg)}")
    except PackageNotFoundError:
        print(f"{pkg:32s} <未安装>")


print("langgraph:", version("langgraph"))

# ============ ① 检查 Pregel.invoke ============
from langgraph.pregel import Pregel
print("\n[Pregel.invoke]")
print("  ", inspect.signature(Pregel.invoke))

# ============ ② 检查 CompiledStateGraph.invoke（agent 真正的类） ============
from langgraph.graph.state import CompiledStateGraph
print("\n[CompiledStateGraph.invoke]")
print("  ", inspect.signature(CompiledStateGraph.invoke))

# ============ ③ 检查 Runnable.invoke（更上层） ============
from langchain_core.runnables import Runnable
print("\n[Runnable.invoke]")
print("  ", inspect.signature(Runnable.invoke))

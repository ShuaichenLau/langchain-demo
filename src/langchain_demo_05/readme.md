https://cloud.fynote.com/share/d/HzIbcRwz

HITL 的典型适用场景包括：

| 场景 | 说明 | 示例 |
| --- | --- | --- |
| **数据操作** | 涉及数据删除、修改的操作 | 批量删除用户记录、更新核心配置 |
| **资金交易** | 涉及金钱的操作 | 执行退款、发放优惠券、调整定价 |
| **对外通知** | 向外部发送消息 | 发送邮件、发布公告、发送短信 |
| **权限变更** | 涉及系统权限的操作 | 添加管理员、修改访问控制 |
| **需要人工输入** | 工具本身是占位符，需要真人回答 | 询问用户确认信息、征求用户意见 |


```shell

conda activate langchain_v1.2
pip install --upgrade "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"
pip install "langchain-core==1.4.0"


:: ============ 1. 激活环境 ============
conda activate langchain_v1.2

:: ============ 2. 备份 ============
pip freeze > C:\Users\Lenovo\backup_before_upgrade.txt
echo ✅ 已备份到 C:\Users\Lenovo\backup_before_upgrade.txt

:: ============ 3. 预演（dry-run）先看影响 ============
pip install --upgrade --dry-run "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"

:: ============ 4. 看完 dry-run 无降级，再执行 ============
pip install --upgrade "langchain==1.3.2" "langgraph==1.2.2" "langgraph-prebuilt==1.1.0"

:: ============ 5. 验证版本 ============
python -c "from importlib.metadata import version; [print(f'{p:28s}{version(p)}') for p in ['langchain','langchain-core','langgraph','langgraph-prebuilt']]"

:: ============ 6. 验证 version 参数 ============
python -c "from langgraph.pregel import Pregel; import inspect; print('version 支持:', 'version' in inspect.signature(Pregel.invoke).parameters)"



pip install "langchain-classic==1.0.1" "langchain-community==0.4.1" "langchain-text-splitters==1.1.0" "deepagents==0.4.12" "langchain-mcp-adapters==0.3.0"
pip install "mcp==1.28.1" "fastmcp==3.4.2" "fastmcp-slim==3.4.2"
pip install "langchain-anthropic==1.4.0" "anthropic==0.88.0" "langchain-google-genai==4.2.1" "google-genai==1.70.0" "langchain-ollama==1.0.1" "ollama==0.6.1"
pip install "dashscope==1.25.6" "tencentcloud-sdk-python==3.1.28" "python-docx==1.2.0" "lark==1.3.1"
pip install "langchain-mongodb==0.11.0" "langgraph-checkpoint-mongodb==0.3.1" "pymongo==4.15.5" "SQLAlchemy==2.0.45"
pip install "uvicorn==0.49.0" "starlette==1.3.1" "sse-starlette==3.4.5" "python-multipart==0.0.32" "pydantic-settings==2.12.0"

```

```shell
:: 1. 核心 import
python -c "from langchain.agents import create_agent; print('✅ create_agent')"
python -c "from langchain.agents.middleware import HumanInTheLoopMiddleware, SummarizationMiddleware; print('✅ middleware')"
python -c "from langgraph.pregel import Pregel; import inspect; print('version:', 'version' in inspect.signature(Pregel.invoke).parameters)"
python -c "from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver; print('✅ MySQL saver')"
python -c "from langgraph.store.mysql import PyMySQLStore; print('✅ MySQL store')"

:: 2. 多模型
python -c "from langchain_deepseek import ChatDeepSeek; print('✅ deepseek')"
python -c "from langchain_openai import ChatOpenAI; print('✅ openai')"
python -c "from langchain_anthropic import ChatAnthropic; print('✅ anthropic')"

:: 3. MCP 生态
python -c "from mcp import ClientSession; print('✅ mcp')"
python -c "from fastmcp import FastMCP; print('✅ fastmcp')"

:: 4. 依赖健康
pip check
```
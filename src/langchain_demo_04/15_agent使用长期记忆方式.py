from langgraph.store.memory import InMemoryStore

# 初始化一个内存存储store
store = InMemoryStore()

# 定义命名空间, 通常包含用户ID和上下文
namespace = ("user1", "preference")

# 写入一个记忆
store.put(
    namespace,
    "fruit",  # key 键
    {"likes": ["苹果", "香蕉"], "dislikes": ["橙子"]}  # value 值 JSON
)

print("读取记忆  fruit")
memory = store.get(namespace, "fruit")
print(memory)

store.put(namespace,
          "chat",
          {"language": "中文", "emotion": "高兴"}
          )

print("读取记忆  chat")
memory = store.get(namespace, "chat")
print(memory)

print("搜索所有记忆 搜魂")
memories = store.search(namespace)
print(memories)


# 更新记忆
store.put(
    namespace,
    "fruit",  # key 键
    {"likes": ["橘子", "西瓜"], "dislikes": ["草莓"]}  # value 值 JSON
)

print(" 更新记忆")
memory = store.get(namespace, "fruit")
print(memory)
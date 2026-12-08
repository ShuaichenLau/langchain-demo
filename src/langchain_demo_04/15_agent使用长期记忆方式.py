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


# 命名空间（namespace）格式为元组格式，建议包含用户ID和上下文特征，这样的层级化命名空间可以更好隔离数据、避免命名空间冲突。
# 键（key）：在命名空间中唯一的一个key，store中put对应key的值后，后续再put相同的key的值，会覆盖当前key的值。
# 键（key）对应的value的值是一个字典结构，该字典中 k,v 内容由用户定义。
# store.put 方法可以传入命名空间（元组类型）、key（字符串类型）、value（字典类型）三个参数。
# store.get方法可以指定namespace和key参数获取对应的value值；store.search方法可以指定namespace参数获取该命名空间中所有的value。


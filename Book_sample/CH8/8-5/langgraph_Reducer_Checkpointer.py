from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 定義狀態結構：用來儲存使用者 ID 與訊息紀錄
class State(TypedDict):
    user_id: int # 預設覆蓋更新
    messages: list[str] # 預設覆蓋更新

# 節點一：更新使用者 ID
def update_user_id(state: State) -> dict:
    print("進入 update_user，收到狀態：", state)
    result = {"user_id": 2} # 登入了新的使用者，覆蓋更新 user_id
    print("update_user 輸出：", result)
    return result

# 節點二：更新使用者訊息
def update_messages(state: State) -> dict:
    print("進入 update_messages，收到狀態：", state)
    result = {"messages": ["好崴寶程式"]} # 新訊息進來，覆蓋更新 messages
    print("update_messages 輸出：", result)
    return result

# 建立圖形
graph = StateGraph(State)

# 新增節點
graph.add_node("update_user", update_user_id)
graph.add_node("update_messages", update_messages)

# 定義執行流程
graph.add_edge(START, "update_user")
graph.add_edge("update_user", "update_messages")
graph.add_edge("update_messages", END)

from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver() # 建立記憶 - Checkpointer（檢查點保存器）

# 編譯圖形，綁定記憶儲存方式
app = graph.compile(checkpointer=memory)

# 初始狀態：使用者 user_id 為 1，訊息為 ["Weibert"]
initial_state = {"user_id": 1, "messages": ["Weibert"]}

# config 設定，傳入執行緒 thread_id
thread_id = "weibert-thread-001" # 指定執行緒 ID
config = {"configurable": {"thread_id": thread_id}} 

# 執行流程
app.invoke(initial_state, config=config)

# 取得該 thread 的最新狀態快照
latest_snapshot = app.get_state(config)  
print(latest_snapshot)  

# 取得該 thread 的所有歷史狀態快照列表
history = list(app.get_state_history(config)) 
print(history)  

print(f"共有 {len(history)} 個檢查點記錄（最新的首先列出）：")
for snapshot in history:
    cid = snapshot.config["configurable"]["checkpoint_id"]
    print(f"- 檢查點 {cid},")
    print(f"- 值: {snapshot.values},")
    print(f"- 下一節點: {snapshot.next} \n")

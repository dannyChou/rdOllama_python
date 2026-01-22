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

# 新增節點：註冊圖中要執行的任務
graph.add_node("update_user", update_user_id)
graph.add_node("update_messages", update_messages)

# 定義節點之間的執行順序（從 START 開始，依序走過所有節點直到 END）
graph.add_edge(START, "update_user") # 從 START 到 update_user
graph.add_edge("update_user", "update_messages") # 再從 update_user 到 update_messages
graph.add_edge("update_messages", END) # 最後流程結束

# 編譯圖形
app = graph.compile()

# 初始狀態：使用者 user_id 為 1，訊息為 ["Weibert"]
initial_state = {"user_id": 1, "messages": ["Weibert"]}

# 執行流程
final_state = app.invoke(initial_state)
print("最終狀態：", final_state)

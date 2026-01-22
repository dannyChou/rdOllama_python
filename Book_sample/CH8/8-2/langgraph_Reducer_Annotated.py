from typing import Annotated, TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END

# 定義狀態（State）結構，指定 Reducer
class State(TypedDict):
    user_id: int  # 預設覆蓋更新
    messages: Annotated[list[str], add]  # 使用加法操作來累積訊息

# 節點一：更新使用者 ID
def update_user_id(state: State) -> dict:
    print("進入 update_user，收到狀態：", state)
    result = {"user_id": 2} # 登入了新的使用者，覆蓋更新 user_id
    print("update_user 輸出：", result)
    return result

# 節點二：累積 messages
def update_messages(state: State) -> dict:
    print("進入 update_messages，收到狀態：", state)
    result = {"messages": ["好崴寶程式"]} # 累積 messages
    print("update_messages 輸出：", result)
    return result

# 創建圖形
graph = StateGraph(State)

# 新增節點
graph.add_node("update_user", update_user_id)
graph.add_node("update_messages", update_messages)

# 定義執行流程（先更新 user_id，再累積 messages）
graph.add_edge(START, "update_user")
graph.add_edge("update_user", "update_messages")
graph.add_edge("update_messages", END)

# 編譯圖形
app = graph.compile()

# 初始狀態：使用者 user_id 為 1，訊息為 ["Weibert"]
initial_state = {"user_id": 1, "messages": ["Weibert"]}

# 執行圖形
final_state = app.invoke(initial_state)
print("最終狀態：", final_state)

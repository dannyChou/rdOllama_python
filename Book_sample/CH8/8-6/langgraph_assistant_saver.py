from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
)

from typing import TypedDict

# 定義狀態類別
class ChatState(TypedDict):
    query: str  # 使用者輸入的問題
    messages: list  # 所有對話歷史
    outputs: list[str]   # 存放當輪回答最終輸出

from langchain_core.messages import HumanMessage, AIMessage

# LLM 回答
def chat_with_llm(state: ChatState):
    prompt = f'''以下是過去的對話紀錄：\n{state["messages"]}\n
    請根據對話歷史回答使用者的問題：「{state["query"]}」\n
    請簡短回答，不超過 30 字：\n'''
    response = llm.invoke(prompt).strip()
    
    state["messages"].append(HumanMessage(content=state["query"]))
    state["messages"].append(AIMessage(content=response))
    
    state["outputs"] = [response]  # 當次最終回答
    return state

from langgraph.graph import StateGraph, START, END

# 設計圖
graph = StateGraph(ChatState)
graph.add_node("chat_with_llm", chat_with_llm)

graph.add_edge(START, "chat_with_llm")
graph.add_edge("chat_with_llm", END)

import uuid
from langgraph.checkpoint.memory import MemorySaver

# 建立記憶 - Checkpointer（檢查點保存器）
memory = MemorySaver() 
compiled_graph = graph.compile(checkpointer=memory) # 編譯圖，綁定記憶儲存方式
thread_id = str(uuid.uuid4())  # 產生唯一 ID，整段對話共享

# 設定執行緒 thread_id 以串接對應的記憶
config = {"configurable": {"thread_id": thread_id}}

# 初始化狀態 State
state = {"query": "", "messages": [], "outputs": []}

# 主迴圈
while True:
    user_query = input(">>> ")  # 請輸入您想查詢的內容
    if user_query.lower() in ["quit", "exit", "bye"]:
        print("感謝你的使用，再見！")
        break

    # 特殊指令處理
    if user_query == "/history":
        history = list(compiled_graph.get_state_history(config))
        print(f"共 {len(history)} 筆對話歷程")
        for i, snap in enumerate(history):
            print(
                f"第 {len(history)-i} 筆 - checkpoint_id: "
                f"{snap.config["configurable"]["checkpoint_id"]}"
            )
            print(f"query: {snap.values.get("query")}")
            print(f"outputs: {snap.values.get("outputs")}\n")
        continue

    elif user_query == "/latest":
        latest = compiled_graph.get_state(config)
        print("最新狀態快照內容")
        print(f"query: {latest.values.get("query")}")
        print(f"outputs: {latest.values.get("outputs")}")
        print(f"messages: {latest.values.get("messages")}")
        continue

    # 將使用者輸入寫入 state["query"]，供後續節點使用
    state["query"] = user_query

    # 執行圖流程，每個節點執行完都會回傳一個新的狀態快照
    for event in compiled_graph.stream(
        state, config=config, stream_mode="values"):
        state = event

    print("\nAI 助手回答：")
    print("\n".join(state["outputs"]))

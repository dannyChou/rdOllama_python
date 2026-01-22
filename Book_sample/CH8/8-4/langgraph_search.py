from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
)

from typing import TypedDict

# 定義狀態類別
class AllState(TypedDict):
    query: str  # 使用者原始查詢
    search_query: str  # DuckDuckGo 和 Wikipedia 共用的搜尋關鍵字
    result: str  # 當前節點執行結果，用來標記目前流程位置
    outputs: list[str]  # 節點輸出內容

from langchain_community.tools import (
    WikipediaQueryRun, DuckDuckGoSearchRun)
from langchain_community.utilities import WikipediaAPIWrapper

# 初始化工具
wiki_api = WikipediaAPIWrapper(lang="zh") # 指定語言為中文
wikipedia_tool = WikipediaQueryRun(api_wrapper=wiki_api)
duckduckgo_tool = DuckDuckGoSearchRun()

# 使用 LLM 清理查詢
def refine_query(state: AllState):
    search_prompt = f"""
    你是一個 AI 助手，請從使用者的輸入問題中提取適合搜尋的關鍵字。
    
    範例：
    - 「請去維基百科搜尋蔡依林」 → "蔡依林"
    - 「去搜尋引擎查詢美國最新新聞」 → "美國最新新聞"
    
    請遵循以下規則：
    1. 只輸出一個最適合搜尋的關鍵字，不要包含其他內容。
    2. 移除特殊符號（如 #, ?, !, @, ", ', ** 等）。
    
    **使用者輸入的問題：**
    「{state["query"]}」
    
    **請輸出最佳搜尋關鍵字（僅輸出關鍵字，不要加解釋）：**
    """
    state["search_query"] = llm.invoke(
        search_prompt).strip().replace("**", "")
    state["result"] = "done_refine_query"
    return state

# 決策邏輯
def decision_logic(state: AllState):
    prompt = (
        "請根據使用者問題選擇工具：\n"
        "- 如果是百科知識，回答 'search_wikipedia'。\n"
        "- 如果是即時新聞或時事，回答 'search_duckduckgo'。\n"
        "- 即使無法理解問題，也請選擇其中一個工具。\n"
        f"使用者的問題是：{state["query"]}\n"
        "請只輸出工具名稱（search_wikipedia 或 search_duckduckgo）："
    )

    response = llm.invoke(prompt).strip().lower()
    
    state["result"] = response
    return state

# Wikipedia 查詢
def search_wikipedia(state: AllState):
    try:
        result = wikipedia_tool.invoke(state["search_query"])
        state["outputs"].append(result)
        state["result"] = "done_search_wikipedia"
    except Exception as e:
        state["outputs"].append(f"Wikipedia 查詢失敗: {e}")
        state["result"] = "done_search_wikipedia"
    return state

# DuckDuckGo 即時搜索
def search_duckduckgo(state: AllState):
    try:
        result = duckduckgo_tool.invoke(state["search_query"])
        state["outputs"].append(result)
        state["result"] = "done_search_duckduckgo"
    except Exception as e:
        state["outputs"].append(f"DuckDuckGo 搜索失敗: {e}")
        state["result"] = "done_search_duckduckgo"
    return state

# 使用 LLM 轉換查詢結果成自然語言
def format_response(state: AllState):
    prompt = f"""
    你是一個 AI 助手，請根據以下查詢結果，提供一個自然語言回答：
    問題：{state["query"]}
    查詢結果：
    {' '.join(state["outputs"])}
    """

    response = llm.invoke(prompt).strip()
    state["outputs"] = [response] 
    state["result"] = "done_format_response"
    return state

from langgraph.graph import StateGraph, START, END

# 構建圖
graph = StateGraph(AllState)

# 添加節點
graph.add_node("refine_query", refine_query)
graph.add_node("search_wikipedia", search_wikipedia)
graph.add_node("search_duckduckgo", search_duckduckgo)
graph.add_node("decision_logic", decision_logic)
graph.add_node("format_response", format_response)

# 添加邊
graph.add_edge(START, "refine_query")
graph.add_edge("refine_query", "decision_logic")
graph.add_conditional_edges(
    "decision_logic",
    lambda state: state["result"],
    {
        "search_wikipedia": "search_wikipedia",
        "search_duckduckgo": "search_duckduckgo"
    }
)
graph.add_edge("search_wikipedia", "format_response")
graph.add_edge("search_duckduckgo", "format_response")
graph.add_edge("format_response", END)

# 編譯圖
compiled_graph = graph.compile()

# 主迴圈
while True:
    user_query = input(">>> ") # 請輸入您想查詢的內容
    if user_query.lower() in ["quit", "exit", "bye"]:
        print("感謝您的使用，再見！")
        break

    # 初始化狀態 State
    state = {
        "query": user_query,
        "search_query": "",
        "result": "",
        "outputs": []
    }

    for event in compiled_graph.stream(state, stream_mode="values"):
        state = event
        print("\n", state) # State 狀態的結構變化

    print("\nAI 助手回答：")
    print("\n".join(state["outputs"]))
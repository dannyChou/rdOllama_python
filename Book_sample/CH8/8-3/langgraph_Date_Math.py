from langchain_ollama import OllamaLLM

# 初始化 Ollama 模型
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
)

from typing import Annotated, TypedDict
from operator import add

# 定義狀態類別
class AllState(TypedDict):
    query: str  # 使用者的查詢
    result: str  # 當前節點的結果
    outputs: Annotated[list[str], add] # 使用 add 作為 Reducer 函式


from datetime import datetime

# 定義節點函式
def get_today_date(state: AllState):
    # 轉換英文星期縮寫為中文
    weekday_map = {
        "Mon": "星期一", "Tue": "星期二", "Wed": "星期三",
        "Thu": "星期四", "Fri": "星期五", "Sat": "星期六", "Sun": "星期日"
    }
    now = datetime.now()
    weekday_en = now.strftime("%a")
    weekday_zh = weekday_map.get(weekday_en, weekday_en)

    # 返回今天的日期和年份
    result = now.strftime(f"今天是 %Y 年 %m 月 %d 日，{weekday_zh}。")
    print("\n", state) # State 狀態的結構變化

    return {
        "outputs": [result], # 將結果新增到 outputs
        "result": "done_get_today_date" # 標記節點執行完成
    }


def calculate_math(state: AllState):
    prompt = (
        "你是數學幫手，請根據使用者的敘述，將其轉換成可執行的 Python 數學算式，"
        "並直接輸出算式（不要加註解、不要回答、只輸出算式）：\n\n"
        f"問題：{state["query"]}"
    )
    try:
        expression = llm.invoke(prompt).strip()
        result = eval(expression)
        print("\n", state) # State 狀態的結構變化
        return {
            "outputs": [f"計算結果是: {expression} = {result}"],
            "result": "done_calculate_math"
        }
    except Exception as e:
        return {
            "outputs": [f"發生錯誤，無法計算：{e}"],
            "result": "done_calculate_math"}


def special_function(state: AllState):
    """
    特殊處理函式，僅在今天是星期一時執行
    """
    special_message = (
        "提醒：今天是星期一，請記得參加早上的部門週會！"
    )
    print("\n", state)  # State 狀態的結構變化

    return {
        "outputs": [special_message],
        "result": "done_special_function" # 標記節點執行完成
    }


def decision_logic(state: AllState):
    """
    使用 LLM 決定應執行的節點
    """
    prompt = (
        "你是一個智慧型 AI 助手，根據使用者的問題，選擇最合適的工具來回答：\n"
        "- 如果問題與日期相關，例如 '今天幾號？'，回答 'get_today_date'。\n"
        "- 如果問題涉及數學計算，例如 '2+2', '幫我算 3*(7+1)',"
        "或 '12 除以 4'，回答 'calculate_math'。\n"
        "- 如果無法理解問題，回答 'unknown'。\n\n"
        f"使用者的問題是：{state["query"]}\n"
        "請僅返回工具名稱，只能回答 'calculate_math' 或"
        "'get_today_date' 或 'unknown'。\n"
    )
    response = llm.invoke(prompt).strip().lower()
    print("\n", state) # State 狀態的結構變化
    return {"result": response}

def unknown_handler(state: AllState):
    print("\n", state) # State 狀態的結構變化
    return {
        "outputs": ["抱歉，我無法理解你的問題，請嘗試重新表述。"],
        "result": "done_unknown"
    }

from langgraph.graph import StateGraph, START, END

# 構建圖
graph = StateGraph(AllState)

# 添加節點
graph.add_node("get_today_date", get_today_date)  # 日期節點
graph.add_node("calculate_math", calculate_math)  # 計算節點
graph.add_node("special_function", special_function)  # 特殊處理節點
graph.add_node("decision_logic", decision_logic)  # 決策邏輯節點
graph.add_node("unknown_handler", unknown_handler)  # 無法判別處理節點

# 添加邊
graph.add_edge(START, "decision_logic")  # 起始節點到決策邏輯
graph.add_conditional_edges(
    "decision_logic",  # 來源節點
    lambda state: state["result"],  # 條件值（來自 state["result"]）
    {  # 條件對應的邊
        "get_today_date": "get_today_date",  # 如果 result 是 "get_today_date"，跳轉到日期節點
        "calculate_math": "calculate_math",  # 如果 result 是 "calculate_math"，跳轉到計算節點
        "unknown": "unknown_handler"  # 如果 result 是 "unknown"，跳轉到無法判別處理節點
    }
)

graph.add_conditional_edges(
    "get_today_date", lambda state: "special_function" if
      "星期一" in state["outputs"][-1] else END,
    {
        "special_function": "special_function", # 跳轉到特殊處理節點
        END: END,  # 如果條件為 END，結束執行
    }
)

graph.add_edge("special_function", END)  # 特殊處理節點執行後結束
graph.add_edge("calculate_math", END)  # 計算節點執行後結束
graph.add_edge("unknown_handler", END) # 無法判別處理節點執行後結束

# 編譯圖
compiled_graph = graph.compile()

# 主程式
if __name__ == "__main__":
    while True:
        user_query = input(">>> ") # 請輸入你想查詢的內容
        if user_query.lower() in ["quit", "exit", "bye"]:
            print("感謝您的使用，再見！")
            break

        # 初始化狀態 State
        state = {"query": user_query, "result": "", "outputs": []} 
        state = compiled_graph.invoke(state)

        print("\n", state) # State 狀態的結構變化

        print("\n AI 助手回答：")
        print("\n".join(state["outputs"]))

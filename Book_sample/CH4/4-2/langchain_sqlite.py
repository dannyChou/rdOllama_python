from langchain_ollama import OllamaLLM
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler)

# 初始化聊天模型
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M',
    callbacks=[StreamingStdOutCallbackHandler()]
)

from langchain_community.utilities import SQLDatabase  

# 初始化資料庫連線（這裡以 SQLite 為例）
db = SQLDatabase.from_uri(
    "sqlite:///./weibert.sqlite3",
    sample_rows_in_table_info = 0
)

# 獲取資料庫結構的函式
def get_db_schema(_):
    """取得資料庫的表格結構"""
    print(db.get_table_info())
    return db.get_table_info()
 
from sqlalchemy.exc import OperationalError  

# 執行 SQL 查詢的函式
def run_query(query):
    """執行 SQL 查詢並處理錯誤"""
    try:
        return db.run(query)
    except (OperationalError, Exception) as e:
        return f"執行查詢時出現錯誤: {e}"

from langchain_core.prompts import ChatPromptTemplate  

# 生成 SQL 查詢語句的提示模板
gen_sql_prompt = ChatPromptTemplate.from_messages([
    ('system', '根據以下的資料庫結構，編寫 SQL 查詢來回答問題：{db_schema}'),
    ('user', '問題是："{input}"。\n請生成符合以下格式的 SQL 查詢語句，'
             '不要添加任何額外解釋，也不要用 markdown 把 SQL 語句包起來')
])

from langchain_core.runnables import RunnablePassthrough

# 定義生成 SQL 查詢語句的邏輯流程
gen_query_chain = (
    RunnablePassthrough.assign(
        db_schema=get_db_schema) # 插入資料庫結構
    | gen_sql_prompt  # 呼叫提示模板
    | llm  # 使用模型生成查詢
)

# 生成自然語言回答的提示模板
gen_answer_prompt = ChatPromptTemplate.from_template("""
根據以下信息生成一個自然語言的回答：
- 問題: {input}
- SQL 查詢: {query}
- 查詢結果: {result}

請直接給出簡潔的回答
""")

# 完整的處理鏈邏輯
db_chain = (
    RunnablePassthrough
        .assign(query=gen_query_chain) # 根據 input 生成 SQL 查詢語句
        .assign(result=lambda x: run_query(x["query"])) # 執行查詢並取得結果
    | gen_answer_prompt  # 組合提示，準備生成回答
    | llm  # 由 LLM 輸出自然語言回答
)

# 主互動邏輯
def main():
    while True:
        user_input = input(">>> ") # 請輸入您想查詢的內容
        if user_input.lower() == 'bye':  # 檢查是否退出
            print("感謝使用，再見！")
            break

        # 若使用者輸入為有效問題（非空白）
        if user_input.strip():
            db_chain.invoke({'input': user_input}) 
            print("\n")
        else:
            print("請輸入有效的問題！")

# 執行主程式
if __name__ == "__main__":
    main()

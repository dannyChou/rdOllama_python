import os

# LangSmith 設定
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "your_api_key"

from langsmith import Client

# 初始化 LangSmith client
client = Client()

# 查詢 llm_trace_demo 專案中最新的一次執行紀錄（run）
runs = client.list_runs(project_name="llm_trace_demo", limit=1)
last_run = list(runs)[0]  # 取得最新的那個 run

# 加上 feedback 評價
client.create_feedback(
    run_id=last_run.id, # 你想評價的那次執行 ID
    key="cat_sentence_quality", # 評價項目的名稱
    score=1.0, # 分數
    comment="好可愛的句子，我愛貓咪！" # 文字評論，補充你對這次執行的評價
)

print("已加上 feedback！")

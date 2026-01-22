from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnableLambda
import os

# LangSmith 設定
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "your_api_key"
os.environ["LANGCHAIN_PROJECT"] = "llm_trace_demo"

# 初始化 Ollama LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
)

# 定義前處理：加上提示前綴
def add_prefix(text):
    return f"請簡短回答：{text}"

# 將前處理包裝為 Runnable
preprocess = RunnableLambda(add_prefix)

# 串接前處理 + LLM
pipeline = preprocess | llm

# 設定 LangSmith 追蹤資訊
config = {
    "run_name": "trace_prefix_and_llm",
    "tags": ["langsmith", "demo", "cat"],
    "metadata": {"author": "好崴寶 Weibert", "topic": "貓咪短句"}
}

# 傳入原始文字
input_text = "請給我講一個與貓咪有關的短句(越短越好)"
result = pipeline.invoke(input_text, config=config)
print(result)

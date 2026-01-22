from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

print("使用 .stream() 逐步獲取 LLM 回應（最多 20 個字）：")
char_count = 0  # 累計字數
MAX_WORDS = 20  # 設定最大字數

for chunk in llm.stream("請簡單介紹人工智慧"):
    print(chunk, end="", flush=True)  # 即時輸出

    char_count += len(chunk)  # 計算 chunk 的字數

    if char_count >= MAX_WORDS:
        print("\n\n**已達 20 個字，停止 LLM 運行**")
        break

from langchain_ollama import OllamaLLM

# 初始化 Ollama LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

# 問 LLM 一個 NBA 數據問題
query = '''孟寶 Mengbert 是 NBA 崴孟球隊的一位籃球明星，他今天表現超好，
請問他在 NBA 這個賽季的場均得分是多少？'''

response = llm.invoke(query)
print(response)

from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

# invoke() - 同步請求
print("\n===== invoke() - 同步請求 =====")
response = llm.invoke("台灣的熱門程式語言有哪些？")
print(response)

from langchain_ollama import OllamaLLM

# 初始化 LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M"
)

# stream() - 串流請求
print("\n===== stream() - 串流請求 =====")
for chunk in llm.stream("台灣的熱門程式語言有哪些？"):
    print(chunk, end="", flush=True)


from langchain_ollama import OllamaLLM

llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

response = llm.invoke("你是我的AI助理，請用一句話介紹一下你自己")
print(response)
from langchain_ollama import OllamaLLM

llm = OllamaLLM(
    model='gemma3:4b-it-q4_K_M'
)

response = llm.invoke("你是我的AI助理，請用一句話介紹一下你自己")
print(response)
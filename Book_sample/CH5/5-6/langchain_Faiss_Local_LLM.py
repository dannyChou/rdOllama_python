from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM

# 初始化嵌入模型
embeddings = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")

# 從本地載入 FAISS
loaded_db = FAISS.load_local(
    folder_path="my_faiss_db",
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

# 設定 LLM
llm = OllamaLLM(
    model='weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M'
)

# 用戶輸入問題
query = "有沒有販賣下午茶的店?"

# 使用 similarity_search 檢索最相似的資料（可設定 k 值）
retrieved_docs = loaded_db.similarity_search(query, k=1)

# 將檢索結果組成文字內容
context = "\n".join(doc.page_content for doc in retrieved_docs)

# 手動建立 Prompt
prompt = f"根據以下資料回答問題：\n{context}\n問題：{query}"

# LLM 生成回應
response = llm.invoke(prompt)
print(response)

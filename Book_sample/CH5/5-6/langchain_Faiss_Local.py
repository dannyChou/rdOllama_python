from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

# 初始化嵌入模型
embeddings = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")

# 建立向量資料庫的文字內容
texts = [
    "崴孟寶幸福下午茶，美好的開端",
    "孟寶服飾店，時尚的開端",
    "夏天藥局，健康安心"]

# 建立FAISS資料庫並保存到本地
vectorstore = FAISS.from_texts(texts, embeddings)
vectorstore.save_local("my_faiss_db")  # 資料庫保存到my_faiss_db資料夾

# 從本地載入資料庫
loaded_db = FAISS.load_local(
    folder_path = "my_faiss_db",
    embeddings = embeddings,
    allow_dangerous_deserialization = True
)

# 設置檢索參數 k=1，只返回最相關的 1 筆結果
results = loaded_db.similarity_search("美好的下午茶", k=1)
print(results)

# 不設置 k
results = loaded_db.similarity_search("美好的下午茶")
print(results)


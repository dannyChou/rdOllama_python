from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.vectorstores.utils import DistanceStrategy

# 建立文件列表
docs = [
    Document(page_content="崴孟喜歡吃公館的高麗菜飯，非常好吃。"),
    Document(page_content="崴孟想要去日本旅遊，吃日本的美食。"),
]

query = "崴孟想要去日本旅遊"

embeddings = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")

# ===============================
# 使用 DistanceStrategy.EUCLIDEAN_DISTANCE（L2 距離）
# ===============================
faiss_index = FAISS.from_documents(
    docs,
    embeddings,
    distance_strategy=DistanceStrategy.EUCLIDEAN_DISTANCE,
)

# 相似性檢索 + 回傳分數（越小越相似）
retrieved_with_scores = faiss_index.similarity_search_with_score(
    query)
print("\n**[L2] 相似性檢索 + 原始距離分數：**")
for doc, score in retrieved_with_scores:
    print(f"- {doc.page_content} (分數: {score:.4f})")

# 相似性檢索 + 相似度分數轉換（0~1，越大越相似）
retrieved_with_scores = (
    faiss_index.similarity_search_with_relevance_scores(query))

print("\n**[L2] 距離轉換後的相似度分數：**")
for doc, score in retrieved_with_scores:
    print(f"- {doc.page_content} (分數: {score:.4f})")

# 相似性檢索（不含分數）
retrieved_docs = faiss_index.similarity_search(query)
print("\n**[L2] 相似性檢索結果（不含分數）：**")
for doc in retrieved_docs:
    print(f"- {doc.page_content}")

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS  # ✅ 修正 FAISS 匯入
from langchain_core.documents import Document

# 初始化嵌入模型
embedding_model = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")

# 建立文件列表
docs = [
    Document(page_content="崴崴孟孟早餐店，一個幸福的早晨"),
    Document(page_content="崴孟快炒，威猛好吃"),
    Document(page_content="孟寶早午餐，永遠幸福寶"),  
    Document(page_content="孟孟的可愛服飾店"),  
]

from langchain_community.vectorstores.utils import DistanceStrategy

# 設定相似度閾值（分數越高越相似）
SIMILARITY_THRESHOLD = 0.98  # 可調整

# 建立 FAISS 索引（使用最大內積作為相似度策略）
faiss_index = FAISS.from_documents(
    docs,
    embedding_model,
    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
)

# 使用者查詢
query = "崴崴孟孟幸福早餐店"

# 根據查詢進行相似性檢索，並回傳符合相似度閾值的文件與其分數
retrieved_docs_with_scores = faiss_index.similarity_search_with_score(
    query,
    score_threshold=SIMILARITY_THRESHOLD
)

# 顯示檢索到的文件內容與相似度分數（分數越高代表越相似）
for doc, score in retrieved_docs_with_scores:
    print(f"- {doc.page_content} (分數: {score:.4f})")

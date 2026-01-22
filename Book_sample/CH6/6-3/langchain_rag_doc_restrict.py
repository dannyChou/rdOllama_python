from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.callbacks.streaming_stdout import (
    StreamingStdOutCallbackHandler)

# 初始化 Ollama LLM
llm = OllamaLLM(
    model="weitsung50110/llama-3-taiwan:8b-instruct-dpo-q4_K_M",
    callbacks=[StreamingStdOutCallbackHandler()]
)

# 初始化 Ollama Embeddings
embeddings = OllamaEmbeddings(
    model='weitsung50110/multilingual-e5-large-instruct:f16')

# 設定 FAISS 檢索時的相似度閾值
SIMILARITY_THRESHOLD = 0.8

# 向量資料庫存儲目錄
persist_directory = "faiss_vectorstore_nba"

# 範例球員數據
import json

with open("nba_data.json", "r", encoding="utf-8") as f:
    nba_data = json.load(f)

import hashlib
import os

# 計算數據哈希值
def calculate_data_hash(data):
    hasher = hashlib.md5()
    hasher.update(str(data).encode('utf-8'))
    return hasher.hexdigest()

# 哈希文件存儲路徑
hash_file_path = os.path.join(
    persist_directory, "data_hash.txt")

# 檢查是否需要更新資料庫
def needs_update(data, hash_file_path):
    new_hash = calculate_data_hash(data)
    if not os.path.exists(hash_file_path):
        return True, new_hash
    with open(hash_file_path, "r") as f:
        existing_hash = f.read().strip()
    return new_hash != existing_hash, new_hash

import shutil
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.vectorstores.utils import DistanceStrategy

# 檢查是否需要更新向量資料庫
update_required, new_hash = needs_update(
    nba_data, hash_file_path)

if os.path.exists(persist_directory) and not update_required:
    print("--- 正在加載現有的向量資料庫 ...")
    vectorstore = FAISS.load_local(
        folder_path=persist_directory,
        embeddings=embeddings,
        allow_dangerous_deserialization=True)
else:
    print("--- 數據已更新，正在重新生成資料庫 ...")

    # 清理舊資料庫
    if os.path.exists(persist_directory):
        print("--- 正在刪除舊的向量資料庫 ...")
        shutil.rmtree(persist_directory)

    # 生成嵌入並儲存數據
    print("--- 正在生成向量資料庫 ...")
    documents = [
        Document(page_content=data["player"], 
                 metadata=data) for data in nba_data]
    print(documents) # 顯示球員 Document 結構

    # 創建 FAISS 向量資料庫
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

    # 保存向量資料庫到本地
    vectorstore.save_local(persist_directory)

    # 保存新的數據哈希值
    with open(hash_file_path, "w") as f:
        f.write(new_hash)
    print("--- 向量資料庫已保存！")

# 提供查詢功能
def query_system():
    while True:
        query = input(">>> ") # 請輸入您想查詢的球員名稱（輸入 'bye' 退出）
        if query.lower() == "bye":
            print("已退出查詢系統。")
            break

        # 檢索並篩選符合閾值的結果
        results_scores = vectorstore.similarity_search_with_score(
            query)

        print("--- 檢索結果（未過濾） ---")
        for doc, score in results_scores:
            print(f"內容: {doc.page_content} | 相似度: {score:.4f}")

        filtered_results = [
            (doc, score) for doc, score in results_scores
            if score > SIMILARITY_THRESHOLD # 相似度越大，代表越相似
        ]

        if filtered_results:
            print("--- 檢索到的相關數據 ---")
            context = "\n".join([
                f"球員: {doc.metadata['player']}, "
                f"場均得分: {doc.metadata['points_per_game']}, "
                f"助攻: {doc.metadata['assists_per_game']}, "
                f"球隊: {doc.metadata['team']}"
                for doc, _ in filtered_results
            ])
            print(context)

            # 組成手動 Prompt
            prompt = (
                f"以下是檢索到的相關數據：\n{context}\n\n"
                f"根據以上數據，回答以下問題：{query}。"
                f"若沒有符合的數據資料，請回答『未找到相關資訊』，"
                f"不得添加任何額外資訊或解釋。"
            )

            llm.invoke(prompt)
            print("\n")

        else:
            print("LLM 不用推理，直接跳出")

query_system()

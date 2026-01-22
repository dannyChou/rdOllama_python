from langchain_ollama import OllamaEmbeddings

query = "崴孟想要去日本旅遊"

embeddings = OllamaEmbeddings(
    model="weitsung50110/multilingual-e5-large-instruct:f16")

vec = embeddings.embed_query("崴孟想要去日本旅遊")
 
import numpy as np

# 計算 L2 範數（模長）
norm = np.linalg.norm(vec)
print(f"原始向量：{vec}")
print(f"向量長度（L2 norm）：{norm:.4f}")
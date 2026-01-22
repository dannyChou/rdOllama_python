text = """崴崴和孟孟今天一起去探險，他們來到了一座神秘的森林。
孟孟小心翼翼地走在崴崴後面，突然，他們看到了一座古老的神廟。

崴崴興奮地說：「我們去裡面看看吧！」孟孟點了點頭，跟著走了進去。
探索完成，回家的路上，孟孟笑說：「世界這麼大，總有新的地方等著我們！」 End!
"""

print(repr(text))  # 顯示文本的實際格式

from langchain_text_splitters.character import (
    RecursiveCharacterTextSplitter)
    
# 使用 RecursiveCharacterTextSplitter，提供多層分割策略
recursive_splitter_graph = RecursiveCharacterTextSplitter(
    separators=["\n\n", "。 ", " "],  # 先按段落拆分，再按句子，最後按單詞
    chunk_size=50, 
    chunk_overlap=10,
    keep_separator=False
)

chunks_recursive_graph = recursive_splitter_graph.split_text(
    text)

# 顯示 RecursiveCharacterTextSplitter（依段落、句子與空格分層遞迴切割）結果
print("RecursiveCharacterTextSplitter（依段落、句子與空格分層遞迴切割）:")
for idx, chunk in enumerate(chunks_recursive_graph):
    print(f"Chunk {idx+1}:\n{chunk}\n{'-'*40}")

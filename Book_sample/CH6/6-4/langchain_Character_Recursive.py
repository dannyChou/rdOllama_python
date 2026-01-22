text = """崴崴和孟孟今天一起去探險，他們來到了一座神秘的森林。
孟孟小心翼翼地走在崴崴後面，突然，他們看到了一座古老的神廟。

崴崴興奮地說：「我們去裡面看看吧！」孟孟點了點頭，跟著走了進去。
探索完成，回家的路上，孟孟笑說：「世界這麼大，總有新的地方等著我們！」 End!
"""

print(repr(text))  # 顯示文本的實際格式

from langchain_text_splitters.character import CharacterTextSplitter

# 使用 CharacterTextSplitter，但不提供 separator
char_splitter = CharacterTextSplitter(
    separator="",  # 將分隔符設為空字串，表示按單個字元切割
    chunk_size=50,  # 每個文本區塊的最大字數
    chunk_overlap=10  # 每個區塊與前一塊的重疊字數
)
chunks_char = char_splitter.split_text(text)

# 顯示CharacterTextSplitter（按固定字數切割，不考慮標點與結構）結果
print("CharacterTextSplitter（按固定字數切割，不考慮標點與結構）:")
for idx, chunk in enumerate(chunks_char):
    print(f"Chunk {idx+1}:\n{chunk}\n{'-'*40}")

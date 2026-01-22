text = """崴崴和孟孟今天一起去探險，他們來到了一座神秘的森林。
孟孟小心翼翼地走在崴崴後面，突然，他們看到了一座古老的神廟。

崴崴興奮地說：「我們去裡面看看吧！」孟孟點了點頭，跟著走了進去。
探索完成，回家的路上，孟孟笑說：「世界這麼大，總有新的地方等著我們！」 End!
"""

print(repr(text))  # 顯示文本的實際格式

from langchain_text_splitters.character import CharacterTextSplitter

# 使用 CharacterTextSplitter，指定標點符號作為 separator
char_splitter = CharacterTextSplitter(
    separator="。",  # 以句號作為主要切割點
    chunk_size=50, 
    chunk_overlap=10
)
chunks_char_sep = char_splitter.split_text(text)

# 顯示CharacterTextSplitter（以句號 '。' 作為分割點）結果
print("CharacterTextSplitter（以句號 '。' 作為分割點）:")
for idx, chunk in enumerate(chunks_char_sep):
    print(f"Chunk {idx+1}:\n{chunk}\n{'-'*40}")

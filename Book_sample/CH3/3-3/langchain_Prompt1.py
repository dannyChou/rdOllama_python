from langchain_core.prompts import PromptTemplate

# 字串提示模板（String Prompt Template）
template = PromptTemplate.from_template(
    "請分享一個與 {subject} 有關的笑話")

# 使用 invoke 方法，並傳入 subject 為 '狗狗'
response = template.invoke({"subject": "狗狗"})
print(response) # [字串提示模板] 輸出

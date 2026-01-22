from langchain_core.runnables import RunnableLambda

# 定義一個函式
def my_function(x):
    return x * 2

# 使用 RunnableLambda 將函式轉換為可執行單元
runnable = RunnableLambda(my_function)

# 執行 Runnable
result = runnable.invoke(5)
print(result)  

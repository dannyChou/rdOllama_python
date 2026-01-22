from pydantic import BaseModel

# 定義輸入參數的 Pydantic 結構
class DateInput(BaseModel):
    location: str
    show_time: bool

from datetime import datetime

# 工具邏輯函式
def get_datetime_info(location: str, show_time: bool) -> str:
    now = datetime.now()
    if show_time:
        return f"{location}現在時間是 {now.strftime('%Y-%m-%d %H:%M:%S')}"
    else:
        return f"{location}今天日期是 {now.strftime('%Y-%m-%d')}"

from langchain_core.tools import StructuredTool

# 使用 StructuredTool（手動指定所有屬性）
get_datetime_info_tool = StructuredTool(
    name="get_datetime_info",
    description="根據地區與是否顯示時間，回傳今天的日期或時間",
    func=get_datetime_info,
    args_schema=DateInput
)

# 執行測試
print(get_datetime_info_tool.invoke({"location": "台北", "show_time": True}))

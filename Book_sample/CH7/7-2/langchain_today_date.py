from datetime import datetime

# 接收地區名稱作為參數，並輸出日期與地區資訊
def get_today_date(location: str) -> str:
    return f"{location}現在的日期是 {
        datetime.now().strftime('%Y 年 %m 月 %d 日，星期%a')}"

from langchain_core.tools import Tool

# 封裝為 Tool（單一字串參數）
get_today_date_tool = Tool(
    name="get_today_date",
    func=get_today_date,
    description="根據提供的地區名稱，回傳今天的日期與星期"
)

# 測試執行：傳入地區名稱
print(get_today_date_tool.invoke("台北"))

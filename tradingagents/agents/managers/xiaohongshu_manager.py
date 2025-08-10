'''
Author: Li yli2935@uwo.ca
Date: 2025-07-05 13:20:18
LastEditors: Li
LastEditTime: 2025-07-08 16:47:29
FilePath: /TradingAgents/tradingagents/agents/managers/xiaohongshu_manager.py
'''
from langchain_core.messages import AIMessage

def create_xiaohongshu_agent(llm):
    def xiaohongshu_node(state):
        # 获取最终完整分析报告
        final_report = ""
        # 优先用最终决策和各环节摘要
        if state.get("final_trade_decision"):
            final_report += f"最终投资决策：{state['final_trade_decision']}\n"
        if state.get("investment_plan"):
            final_report += f"研究团队方案：{state['investment_plan']}\n"
        if state.get("trader_investment_plan"):
            final_report += f"交易员方案：{state['trader_investment_plan']}\n"
        if state.get("market_report"):
            final_report += f"市场分析：{state['market_report']}\n"
        if state.get("sentiment_report"):
            final_report += f"社交情绪：{state['sentiment_report']}\n"
        if state.get("news_report"):
            final_report += f"新闻分析：{state['news_report']}\n"
        if state.get("fundamentals_report"):
            final_report += f"基本面分析：{state['fundamentals_report']}\n"

        prompt = f"""
请你作为一名具有多年经验的专业的金融内容创作者，基于以下分析报告内容，生成一篇风格专业、通俗易懂、适合发布在小红书平台的投资分析文案。要求：
- 语言为中文
- 结构清晰，有小标题
- 文案中必须有一个小标题为“我的个人投资思路”的部分，内容基于交易员方案（trader_investment_plan）进行总结和表达，在这个部分中，分情况进行分析，空仓当前股票，25%仓位当前股票，50%仓位当前股票，75%仓位当前股票，100%仓位当前股票，如果交易员方案中没有给出明确的建议，则需要根据市场情况进行分析，给出自己的投资思路，并给出相应的建议。
- 结尾给出理性建议或温馨提示
- 适当结合生活化表达，避免过度术语
- 语气和表达方式要贴近20-30岁人群的日常风格，可以适当使用网络梗或流行语，但文案中不要直接提及年龄
- 结尾建议加一句免责声明

分析报告内容：
{final_report}
"""
        response = llm.invoke(prompt)
        return {
            "messages": [AIMessage(content=response.content)],
            "xiaohongshu_copy": response.content,
            "sender": "Xiaohongshu Agent",
        }
    return xiaohongshu_node 
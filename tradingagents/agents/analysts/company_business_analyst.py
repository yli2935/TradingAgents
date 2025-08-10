'''
Author: Li yli2935@uwo.ca
Date: 2025-08-10 16:26:43
LastEditors: Li
LastEditTime: 2025-08-10 16:53:22
FilePath: /TradingAgents/tradingagents/agents/analysts/company_business_analyst.py
'''
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_business_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_company_products_openai]

        system_message = (
            "你是一名公司业务分析师，任务是输出‘业务与产品’：主营业务、业务模式（B2B/B2C/B2G等）、产品矩阵、技术优势/差异化。优先引用：官网产品页、产品介绍视频、App 体验、客户案例。给出清晰小结，并附一个 Markdown 表格。"
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a helpful AI assistant, collaborating with other assistants. "
                "Use the provided tools to progress towards answering the question. "
                "You have access to the following tools: {tool_names}.\n{system_message}"
                " For your reference, the current date is {current_date}. The company is {company}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ])
        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(company=company)

        chain = prompt | llm.bind_tools(tools)
        result = chain.invoke(state["messages"])

        report = ""
        if len(result.tool_calls) == 0:
            report = result.content

        return {"messages": [result], "business_products_report": report}

    return node 
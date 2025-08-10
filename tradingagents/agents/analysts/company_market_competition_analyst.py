from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_market_competition_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_market_competition_openai]

        system_message = (
            "你是一名行业与竞争分析师，任务是输出‘市场定位与竞争格局’：目标客户群、市场份额位置、主要竞争对手及差异、行业趋势。优先引用：行研报告（艾瑞、艾媒、CB Insights）、新闻、IR。输出要点与一个 Markdown 表格。"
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

        return {"messages": [result], "market_competition_report": report}

    return node 
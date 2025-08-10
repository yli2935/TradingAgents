from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_financials_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_company_financials_openai]

        system_message = (
            "你是一名财务分析师，任务是输出‘财务状况（如可查）’：营收与利润、融资情况（轮次/金额/投资方）、成本结构与盈利模式。优先引用：招股书、Crunchbase、36氪、天眼查。输出要点与一个 Markdown 表格。"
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

        return {"messages": [result], "financial_report_company": report}

    return node 
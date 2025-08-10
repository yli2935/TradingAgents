from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_clients_partners_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_clients_partners_openai]

        system_message = (
            "你是一名客户与生态分析师，任务是输出‘客户与合作伙伴’：客户类型与案例、客户满意度（若可得）、生态伙伴与上下游整合。优先引用：官网案例、新闻稿、社交媒体、行业活动资料。输出要点与一个 Markdown 表格。"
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

        return {"messages": [result], "clients_partners_report": report}

    return node 
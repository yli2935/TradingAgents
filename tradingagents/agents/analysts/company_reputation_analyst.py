from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_reputation_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_company_reputation_openai]

        system_message = (
            "你是一名舆情与声誉分析师，任务是输出‘舆情与声誉’：近期媒体报道（正负面）、用户口碑（争议点）、品牌影响力（上榜等）。优先引用：新闻搜索、知乎、小红书、微博、Reddit、Trustpilot。输出要点与一个 Markdown 表格。"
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

        return {"messages": [result], "reputation_report": report}

    return node 
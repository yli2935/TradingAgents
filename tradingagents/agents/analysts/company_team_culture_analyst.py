from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_team_culture_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_team_culture_openai]

        system_message = (
            "你是一名组织与文化分析师，任务是输出‘团队与文化’：创始与高管团队（履历/风格）、组织结构与用人策略、企业文化与价值观、福利与社会责任。优先引用：LinkedIn、Glassdoor、公开演讲/访谈。输出要点与一个 Markdown 表格。"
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

        return {"messages": [result], "team_culture_report": report}

    return node 
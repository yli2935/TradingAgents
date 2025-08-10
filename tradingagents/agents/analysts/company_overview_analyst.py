from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

def create_company_overview_analyst(llm, toolkit):
    def node(state):
        current_date = state["trade_date"]
        company = state["company_of_interest"]
        tools = [toolkit.get_company_overview_openai]

        system_message = (
            "你是一名公司研究员，任务是输出‘公司概况（基本信息）’：成立时间与历史沿革、所在地与办公地点、公司规模、法律结构（上市/私营/子公司等）。优先引用：官网关于我们、百科、企查查、天眼查、LinkedIn、Crunchbase。给出关键信息的要点列表，并在末尾附一个简洁 Markdown 表格。"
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

        return {"messages": [result], "overview_report": report}

    return node 
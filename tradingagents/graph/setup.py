# TradingAgents/graph/setup.py

from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode

from tradingagents.agents import *
from tradingagents.agents.utils.agent_states import AgentState
from tradingagents.agents.utils.agent_utils import Toolkit

from .conditional_logic import ConditionalLogic


class GraphSetup:
    """Handles the setup and configuration of the agent graph."""

    def __init__(
        self,
        quick_thinking_llm: ChatOpenAI,
        deep_thinking_llm: ChatOpenAI,
        toolkit: Toolkit,
        tool_nodes: Dict[str, ToolNode],
        bull_memory,
        bear_memory,
        trader_memory,
        invest_judge_memory,
        risk_manager_memory,
        conditional_logic: ConditionalLogic,
    ):
        """Initialize with required components."""
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm
        self.toolkit = toolkit
        self.tool_nodes = tool_nodes
        self.bull_memory = bull_memory
        self.bear_memory = bear_memory
        self.trader_memory = trader_memory
        self.invest_judge_memory = invest_judge_memory
        self.risk_manager_memory = risk_manager_memory
        self.conditional_logic = conditional_logic

    def setup_graph(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        generate_xiaohongshu_copy=False,
        mode: str = "trading",
    ):
        """Set up and compile the agent workflow graph.

        Args:
            selected_analysts (list): List of analyst types to include.
            mode (str): 'trading' or 'company'
        """
        if len(selected_analysts) == 0:
            raise ValueError("Trading Agents Graph Setup Error: no analysts selected!")

        # Company analysis mode: linear pipeline of 8 sections
        if mode == "company":
            workflow = StateGraph(AgentState)

            # Build mapping
            analyst_nodes = {}
            delete_nodes = {}
            tool_nodes = {}

            mapping = {
                "overview": (create_company_overview_analyst, "overview"),
                "business": (create_company_business_analyst, "business"),
                "market_competition": (create_company_market_competition_analyst, "market_competition"),
                "financials": (create_company_financials_analyst, "financials"),
                "team_culture": (create_company_team_culture_analyst, "team_culture"),
                "clients_partners": (create_company_clients_partners_analyst, "clients_partners"),
                "reputation": (create_company_reputation_analyst, "reputation"),
                "strategy": (create_company_strategy_analyst, "strategy"),
            }

            def make_company_should_continue(tool_key: str, display_key_cap: str):
                def _should_continue(state: AgentState):
                    messages = state["messages"]
                    last_message = messages[-1]
                    if getattr(last_message, "tool_calls", None):
                        return f"tools_{tool_key}"
                    return f"Msg Clear {display_key_cap}"
                return _should_continue

            for key in selected_analysts:
                if key not in mapping:
                    raise ValueError(f"Unknown company analyst: {key}")
                creator, tool_key = mapping[key]
                analyst_nodes[key] = creator(self.quick_thinking_llm, self.toolkit)
                delete_nodes[key] = create_msg_delete()
                tool_nodes[key] = self.tool_nodes[tool_key]

            # Add nodes
            for key in selected_analysts:
                display_cap = key.capitalize()
                workflow.add_node(f"{display_cap} Analyst", analyst_nodes[key])
                workflow.add_node(f"Msg Clear {display_cap}", delete_nodes[key])
                workflow.add_node(f"tools_{key}", tool_nodes[key])

            # Edges
            first = selected_analysts[0]
            workflow.add_edge(START, f"{first.capitalize()} Analyst")

            for i, key in enumerate(selected_analysts):
                display_cap = key.capitalize()
                current_analyst = f"{display_cap} Analyst"
                current_tools = f"tools_{key}"
                current_clear = f"Msg Clear {display_cap}"
                should_continue_fn = make_company_should_continue(key, display_cap)
                workflow.add_conditional_edges(
                    current_analyst,
                    should_continue_fn,
                    [current_tools, current_clear],
                )
                workflow.add_edge(current_tools, current_analyst)

                if i < len(selected_analysts) - 1:
                    next_key = selected_analysts[i + 1]
                    workflow.add_edge(current_clear, f"{next_key.capitalize()} Analyst")
                else:
                    workflow.add_edge(current_clear, END)

            return workflow.compile()

        # Trading mode (legacy)
        # Create analyst nodes
        analyst_nodes = {}
        delete_nodes = {}
        tool_nodes = {}

        if "market" in selected_analysts:
            analyst_nodes["market"] = create_market_analyst(
                self.quick_thinking_llm, self.toolkit
            )
            delete_nodes["market"] = create_msg_delete()
            tool_nodes["market"] = self.tool_nodes["market"]

        if "social" in selected_analysts:
            analyst_nodes["social"] = create_social_media_analyst(
                self.quick_thinking_llm, self.toolkit
            )
            delete_nodes["social"] = create_msg_delete()
            tool_nodes["social"] = self.tool_nodes["social"]

        if "news" in selected_analysts:
            analyst_nodes["news"] = create_news_analyst(
                self.quick_thinking_llm, self.toolkit
            )
            delete_nodes["news"] = create_msg_delete()
            tool_nodes["news"] = self.tool_nodes["news"]

        if "fundamentals" in selected_analysts:
            analyst_nodes["fundamentals"] = create_fundamentals_analyst(
                self.quick_thinking_llm, self.toolkit
            )
            delete_nodes["fundamentals"] = create_msg_delete()
            tool_nodes["fundamentals"] = self.tool_nodes["fundamentals"]

        # Create researcher and manager nodes
        bull_researcher_node = create_bull_researcher(
            self.quick_thinking_llm, self.bull_memory
        )
        bear_researcher_node = create_bear_researcher(
            self.quick_thinking_llm, self.bear_memory
        )
        research_manager_node = create_research_manager(
            self.deep_thinking_llm, self.invest_judge_memory
        )
        trader_node = create_trader(self.quick_thinking_llm, self.trader_memory)

        # Create risk analysis nodes
        risky_analyst = create_risky_debator(self.quick_thinking_llm)
        neutral_analyst = create_neutral_debator(self.quick_thinking_llm)
        safe_analyst = create_safe_debator(self.quick_thinking_llm)
        risk_manager_node = create_risk_manager(
            self.deep_thinking_llm, self.risk_manager_memory
        )

        # Create workflow
        workflow = StateGraph(AgentState)

        # Add analyst nodes to the graph
        for analyst_type, node in analyst_nodes.items():
            workflow.add_node(f"{analyst_type.capitalize()} Analyst", node)
            workflow.add_node(
                f"Msg Clear {analyst_type.capitalize()}", delete_nodes[analyst_type]
            )
            workflow.add_node(f"tools_{analyst_type}", tool_nodes[analyst_type])

        # Add other nodes
        workflow.add_node("Bull Researcher", bull_researcher_node)
        workflow.add_node("Bear Researcher", bear_researcher_node)
        workflow.add_node("Research Manager", research_manager_node)
        workflow.add_node("Trader", trader_node)
        workflow.add_node("Risky Analyst", risky_analyst)
        workflow.add_node("Neutral Analyst", neutral_analyst)
        workflow.add_node("Safe Analyst", safe_analyst)
        workflow.add_node("Risk Judge", risk_manager_node)

        # Define edges
        # Start with the first analyst
        first_analyst = selected_analysts[0]
        workflow.add_edge(START, f"{first_analyst.capitalize()} Analyst")

        # Connect analysts in sequence
        for i, analyst_type in enumerate(selected_analysts):
            current_analyst = f"{analyst_type.capitalize()} Analyst"
            current_tools = f"tools_{analyst_type}"
            current_clear = f"Msg Clear {analyst_type.capitalize()}"

            # Add conditional edges for current analyst
            workflow.add_conditional_edges(
                current_analyst,
                getattr(self.conditional_logic, f"should_continue_{analyst_type}"),
                [current_tools, current_clear],
            )
            workflow.add_edge(current_tools, current_analyst)

            # Connect to next analyst or to Bull Researcher if this is the last analyst
            if i < len(selected_analysts) - 1:
                next_analyst = f"{selected_analysts[i+1].capitalize()} Analyst"
                workflow.add_edge(current_clear, next_analyst)
            else:
                workflow.add_edge(current_clear, "Bull Researcher")

        # Add remaining edges
        workflow.add_conditional_edges(
            "Bull Researcher",
            self.conditional_logic.should_continue_debate,
            {
                "Bear Researcher": "Bear Researcher",
                "Research Manager": "Research Manager",
            },
        )
        workflow.add_conditional_edges(
            "Bear Researcher",
            self.conditional_logic.should_continue_debate,
            {
                "Bull Researcher": "Bull Researcher",
                "Research Manager": "Research Manager",
            },
        )
        workflow.add_edge("Research Manager", "Trader")
        workflow.add_edge("Trader", "Risky Analyst")
        workflow.add_conditional_edges(
            "Risky Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Safe Analyst": "Safe Analyst",
                "Risk Judge": "Risk Judge",
            },
        )
        workflow.add_conditional_edges(
            "Safe Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Neutral Analyst": "Neutral Analyst",
                "Risk Judge": "Risk Judge",
            },
        )
        workflow.add_conditional_edges(
            "Neutral Analyst",
            self.conditional_logic.should_continue_risk_analysis,
            {
                "Risky Analyst": "Risky Analyst",
                "Risk Judge": "Risk Judge",
            },
        )

        workflow.add_edge("Risk Judge", END)

        # 如果需要生成小红书文案，添加节点和连边
        if generate_xiaohongshu_copy:
            xiaohongshu_agent_node = create_xiaohongshu_agent(self.deep_thinking_llm)
            workflow.add_node("Xiaohongshu Agent", xiaohongshu_agent_node)
            workflow.add_edge("Risk Judge", "Xiaohongshu Agent")
            workflow.add_edge("Xiaohongshu Agent", END)
        graph = workflow.compile()

        # Compile and return
        return graph
        

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

# Create a custom config
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"
config["backend_url"] = "https://api.openai.com/v1"
config["deep_think_llm"] = "o4-mini"
config["quick_think_llm"] = "gpt-4o-mini"
config["max_debate_rounds"] = 1
config["online_tools"] = True
config["analysis_mode"] = "company"

selected_company_sections = [
    "overview",
    "business",
    "market_competition",
    "financials",
    "team_culture",
    "clients_partners",
    "reputation",
    "strategy",
]

# Initialize with custom config
ta = TradingAgentsGraph(debug=True, config=config, selected_analysts=selected_company_sections)

# forward propagate
_, report = ta.propagate("NVIDIA", "2025-07-07")
print(report)

# Optionally: reflect (legacy trading only)
# ta.reflect_and_remember(1000)

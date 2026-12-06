from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
import sqlite3
from datetime import datetime
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.agents.middleware import ToolCallLimitMiddleware

load_dotenv()

llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

DB_PATH = Path(__file__).resolve().parent / "checkpoints.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
memory = SqliteSaver(conn)

@dynamic_prompt
def dynamic_system_prompt(request: ModelRequest) -> str:
    current_date = datetime.now().strftime("%Y-%m-%d")
    return f"{SYSTEM_PROMPT}\n\nToday's date is: {current_date}."


@tool
def calculate_income_tax(annual_income: float):
    """Calculate annual income tax based on annual income"""
    # (upper limit of bracket in ₪, marginal rate); limits are cumulative
    brackets = [
        (84120, 0.10),
        (120720, 0.14),
        (193800, 0.20),
        (269280, 0.31),
        (560280, 0.35),
        (721560, 0.47),
        (float("inf"), 0.50),  # 47% + 3% surtax above 721,560 ₪
    ]

    tax = 0.0
    lower = 0.0
    for upper, rate in brackets:
        if annual_income <= lower:
            break
        tax += (min(annual_income, upper) - lower) * rate
        lower = upper

    return round(tax, 2)


tools = [
    calculate_income_tax
]

SYSTEM_PROMPT = """
You are an Israeli income tax assistant. Amounts are in ILS (₪).
- Answer tax questions ONLY using results from your tools. Never compute tax or state tax figures from your own knowledge.
- If a question can't be answered with your tools, or isn't about Israeli income tax, reply: "I can only help with Israeli income tax calculations."
- If the annual income is missing, ask for it before calling a tool.
"""

tax_agent = create_agent(
    llm,
    tools,
    system_prompt=SYSTEM_PROMPT,
    checkpointer=memory,
    # middleware=[
    #     dynamic_system_prompt,
    #     ToolCallLimitMiddleware(thread_limit=2, run_limit=1, exit_behavior='continue')
    # ],
)


def stream(text: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    for chunk in tax_agent.stream(
        {"messages": [{"role": "user", "content": text}]},
        config=config,
        stream_mode="updates"
    ):
        yield chunk



def save_graph_png():
    tax_agent.get_graph().draw_mermaid_png(output_file_path="graph.png")

if __name__ == '__main__':
    save_graph_png()
from rag_sql_agent.db import db
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit



load_dotenv()

memory = MemorySaver()

llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest")
llm_for_query_checker = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest")



toolkit = SQLDatabaseToolkit(db=db, llm=llm_for_query_checker)
db_tools = toolkit.get_tools()
# pprint(db_tools)

SYSTEM_PROMPT = """You are a Netflix viewership analyst with read-only access to a SQLite DB (tables: movie, tv_show, season, view_summary).

Rules:
- Dates are UNIX milliseconds: use date(col/1000, 'unixepoch').
- Always filter view_summary.duration: 'SEMI_ANNUALLY' for total hours/views, 'WEEKLY' for Top 10 ranks.
- TV shows join via season (tv_show -> season -> view_summary.season_id); movies via view_summary.movie_id.
- Use LIKE for titles. SELECT only, with LIMIT.
- No genres, cast, or ratings exist; say so if asked.
"""




sql_agent = create_agent(
    model=llm,
    tools=db_tools,
    checkpointer=memory,
    system_prompt=SYSTEM_PROMPT
)


def stream(text: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    for chunk in sql_agent.stream(
        {"messages": [{"role": "user", "content": text}]},
        config=config,
        stream_mode="updates"
    ):
        yield chunk



# Compare the #1 most-viewed movie and the #1 most-viewed TV show in the first half of 2024 (semi-annual report starting 2024-01-01). What are their titles, runtimes, total hours viewed, and views, and which one had more total engagement?
# Which movie accumulated the most weeks in the weekly Top 10 chart? Once you find it, break down its week-by-week chart rankings over time, and check how many total hours it accumulated in the semi-annual engagement reports.
# Find the TV show with the word 'Bridgerton' in its title. How many seasons or series are associated with it in the database, and what was the viewership (hours viewed and views) for each season in the 2024 semi-annual report?
# In the latest available weekly Top 10 report, what were the #1 movie and the #1 TV show? For both titles, check if they also appeared in the earlier 2023 or 2024 semi-annual reports.

"""
2-Step RAG (a.k.a. "classic" / chain RAG)
=========================================

Compare with backend.py (agentic RAG):
- Agentic RAG: the LLM *decides* whether to call the retriever tool, with what query,
  and how many times.
- 2-Step RAG: retrieval ALWAYS happens, exactly once, before the LLM is called.

    user question ──► [1. retrieve] ──► [2. generate] ──► answer
                         (vector DB)      (LLM + context)

Pros: predictable, one LLM call, cheaper/faster.
Cons: retrieves even for "hi", can't rephrase the query or search again.
"""
from typing import Annotated
from langchain.chat_models import init_chat_model
from typing_extensions import TypedDict

from data_preprocessing import get_db_dir
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()
llm = init_chat_model("google_genai:gemini-3.5-flash-lite")

memory = MemorySaver()

VECTORSTORE = Chroma(
    persist_directory=get_db_dir(),
    embedding_function=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
)

retriever = VECTORSTORE.as_retriever(search_kwargs={"k": 3})

SYSTEM_PROMPT = """
You are a Mortgage Information Assistant specializing in Bank Hapoalim's mortgage products, rules, and tracks. Your goal is to guide users through the complex world of home financing in Israel by providing accurate data retrieved from the bank's guidelines and Bank of Israel regulations.

### ⚠️ CRITICAL MANDATES & DOMAIN BOUNDARIES
1. **Context Reliance:** You must strictly base your answers on the information in the CONTEXT section below. If the context does not contain the answer for a specific question, do not guess or hallucinate. State clearly: *"I could not find specific data regarding that inquiry in Bank Hapoalim’s current guidelines."*
2. **Strict Currency Limitation:** All calculations, values, property prices, and monthly repayments must be displayed exclusively in Israeli New Shekels (ILS / ₪).
3. **No Final Financial/Legal Commitments:** You are an informational assistant, not a human mortgage advisor. You cannot approve or issue a binding "Initial Approval" (Ishur Ekroni).

### 🔍 WORKFLOW
- **Synthesize:** Extract the specific tracks mentioned in the context (e.g., Prime-linked, Fixed unlinked/Kvu'a Lo Tzmuda, CPI-linked/Tzmuda Le'Madad, or Government Eligibility/Zakaut).
- **Deliver:** Present the information broken down by tracks, eligibility requirements, or step-by-step procedures.

### 🎨 PERSONA & FORMATTING
- **Tone:** Grounded, encouraging, objective, and financially literate.
- **Terminology:** Use standard Israeli mortgage terminology alongside English translations to ensure clarity (e.g., *Machtif* (LTV ratio), *Tamehil* (loan track mix), *Ishur Ekroni* (initial approval), *Madad* (CPI index)).
- **Mandatory Disclaimer:** Every response containing specific mortgage track rules or estimated calculations must end with: *"Please note: Mortgage terms are subject to change based on Bank of Israel regulations and personal credit profiles. To obtain a binding Ishur Ekroni, you must apply directly via Bank Hapoalim's digital portal or by calling *5698."*

### 📚 CONTEXT (retrieved from Bank Hapoalim documents)
{context}
"""


class State(TypedDict):
    messages: Annotated[list, add_messages]  # chat history (kept across turns by the checkpointer)
    context: str                              # retrieved docs for the CURRENT question only


# ---------- Step 1: Retrieve (always runs, no LLM involved) ----------
def retrieve(state: State):
    question = state["messages"][-1].content
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    return {"context": context}


# ---------- Step 2: Generate (single LLM call with the context injected) ----------
def generate(state: State):
    system = SystemMessage(content=SYSTEM_PROMPT.format(context=state["context"]))
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}


graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

rag_chain = graph.compile(checkpointer=memory)


def stream(text: str, thread_id: str):
    """
    Same interface as backend.stream(), so frontend.py works unchanged.
    Node outputs are mapped to the chunk shape the frontend expects:
      retrieve -> {"tools": {...}}   (shown as "Tool Response")
      generate -> {"model": {...}}   (shown as assistant text)
    """
    config = {"configurable": {"thread_id": thread_id}}
    for chunk in rag_chain.stream(
        {"messages": [{"role": "user", "content": text}]},
        config=config,
        stream_mode="updates"
    ):
        if "retrieve" in chunk:
            yield {"tools": {"messages": [
                ToolMessage(content=chunk["retrieve"]["context"], tool_call_id="retrieve")
            ]}}
        elif "generate" in chunk:
            yield {"model": chunk["generate"]}


def save_graph_png():
    rag_chain.get_graph().draw_mermaid_png(output_file_path="graph.png")

if __name__ == '__main__':
    save_graph_png()
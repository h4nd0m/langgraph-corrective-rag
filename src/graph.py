from typing import TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from nodes import RAGNodes


class GraphState(TypedDict):
    question: str
    search_query: str
    documents: list[Document]
    need_web_search: bool
    retry_count: int
    grounded: str
    generation: str


def build_baseline_graph(nodes: RAGNodes):
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve_faiss", nodes.retrieve_faiss)
    workflow.add_node("generate_answer", nodes.generate_answer)

    workflow.add_edge(START, "retrieve_faiss")
    workflow.add_edge("retrieve_faiss", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()
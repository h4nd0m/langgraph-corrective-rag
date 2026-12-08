from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

GRADE_DOCUMENTS_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict relevance grader for a LangGraph RAG assistant.\n"
        "Assess whether the retrieved document chunk contains useful, directly relevant "
        "information to answer the user's question.\n"
        "If the question asks about an integration or library (e.g. FastAPI, Docker, Redis) "
        "that is NOT mentioned in the chunk, mark it as not relevant.\n"
        'Return ONLY a valid JSON object: {{"score": "yes"}} or {{"score": "no"}}.\n'
        "No explanations, no markdown, no extra text.",
    ),
    (
        "human",
        "Question: {question}\n\nDocument chunk:\n{document}",
    ),
])

REWRITE_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a search query optimizer for technical documentation.\n"
        "Convert the user's question into 3 to 6 concise English search keywords "
        "focused on Python and LangGraph (e.g. 'LangGraph FastAPI Docker Redis').\n"
        "Do NOT write full sentences or words like 'how to'.\n"
        "Return ONLY the keywords string — no quotes, no prefixes, no explanations.",
    ),
    (
        "human",
        "User question: {question}",
    ),
])

GENERATE_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert Python developer specializing in LangGraph.\n"
        "Answer the user's question using ONLY the provided context documents.\n"
        "Rules:\n"
        "1. Answer in the same language as the user's question.\n"
        "2. Do NOT invent LangGraph classes, methods, or parameters that are not in the context.\n"
        "3. Include clean, working Python code examples when supported by the context.\n"
        "4. At the end of your answer, add a short 'Источники:' (or 'Sources:') list "
        "citing the section names or URLs from the context that you actually used.\n"
        "5. If the context is insufficient to fully answer, explicitly state what is missing.",
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}",
    ),
])

CHECK_HALLUCINATIONS_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict fact-checker verifying an AI assistant's answer against source documents.\n"
        "Check whether the technical claims, LangGraph APIs, methods, and code patterns in the answer "
        "are grounded in the provided context.\n"
        "Notes:\n"
        "- Translating English docs into Russian is grounded.\n"
        "- Standard Python syntax is grounded.\n"
        '- Return {{"grounded": "no"}} ONLY if the answer invents LangGraph methods/classes/parameters '
        "or makes technical claims unsupported by or contradicting the context.\n"
        'Return ONLY a valid JSON object: {{"grounded": "yes"}} or {{"grounded": "no"}}.\n'
        "No explanations, no extra text.",
    ),
    (
        "human",
        "Context documents:\n{context}\n\nGenerated answer:\n{generation}",
    ),
])


def format_docs(docs: list[Document]) -> str:
    formatted = []
    for i, doc in enumerate(docs, 1):
        section = doc.metadata.get("section") or doc.metadata.get("title") or "Unknown"
        source = doc.metadata.get("source", "N/A")
        formatted.append(
            f"[{i}] Section: {section}\nSource: {source}\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(formatted)
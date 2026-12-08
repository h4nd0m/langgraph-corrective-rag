from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from prompts import GENERATE_ANSWER_PROMPT, format_docs


class RAGNodes:
    def __init__(
        self,
        vectorstore: FAISS,
        llm_generator: BaseChatModel,
        llm_critic: BaseChatModel | None = None,
        k_retrieve: int = 3,
    ):
        self.vectorstore = vectorstore
        self.llm_generator = llm_generator
        self.llm_critic = llm_critic
        self.k_retrieve = k_retrieve
        self.generate_chain = GENERATE_ANSWER_PROMPT | llm_generator | StrOutputParser()

    def retrieve_faiss(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state["question"]
        docs = self.vectorstore.similarity_search(question, k=self.k_retrieve)
        print(f"[retrieve_faiss] найдено чанков: {len(docs)}")
        return {"documents": docs}

    def generate_answer(self, state: dict[str, Any]) -> dict[str, Any]:
        question = state["question"]
        docs = state.get("documents", [])
        context = format_docs(docs) if docs else "Контекст не найден."
        generation = self.generate_chain.invoke({"context": context, "question": question})
        print(f"[generate_answer] сгенерировано символов: {len(generation)}")
        return {"generation": generation}
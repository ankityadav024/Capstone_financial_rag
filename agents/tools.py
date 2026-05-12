from crewai.tools import tool

from rag_pipeline import (
    load_rag_pipeline,
    ask_question
)

rag_chain = load_rag_pipeline()

@tool("Financial RAG Tool")
def financial_rag_tool(query: str) -> str:
    """
    Retrieves ESG and financial insights
    from vector database using RAG.
    """

    response = ask_question(
        rag_chain,
        query
    )

    return response["answer"]

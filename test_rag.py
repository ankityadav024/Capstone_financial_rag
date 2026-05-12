from rag_pipeline import load_rag_pipeline, ask_question

chain = load_rag_pipeline()

response = ask_question(
    chain,
    "What are the carbon emission targets mentioned in the ESG reports?"
)

print(response["answer"])

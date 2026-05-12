from fastapi import FastAPI

from pydantic import BaseModel

from agents.crew_setup import run_financial_crew

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.get("/")
def home():
    return {"message": "Financial Agentic RAG API Running"}

@app.post("/query")
def query_rag(request: QueryRequest):

    result = run_financial_crew(request.query)

    return {
        "query": request.query,
        "response": str(result)
    }

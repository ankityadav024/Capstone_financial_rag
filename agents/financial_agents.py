import os

from dotenv import load_dotenv

from crewai import Agent, LLM

from agents.tools import financial_rag_tool

load_dotenv()

llm = LLM(
    model="gemini/gemini-flash-lite-latest",
    api_key=os.getenv("GOOGLE_API_KEY")
)

retriever_agent = Agent(
    role="Financial Retriever Agent",

    goal="""
    Retrieve ESG, sustainability and financial
    information from company reports.
    """,

    backstory="""
    Expert in financial document retrieval,
    ESG metrics and sustainability reports.
    """,

    tools=[financial_rag_tool],

    llm=llm,

    verbose=True
)

analysis_agent = Agent(
    role="Financial Analysis Agent",

    goal="""
    Analyze retrieved ESG and financial insights.
    """,

    backstory="""
    Senior ESG financial analyst with expertise
    in sustainability and operational performance.
    """,

    tools=[financial_rag_tool],

    llm=llm,

    verbose=True
)

risk_agent = Agent(
    role="Risk Assessment Agent",

    goal="""
    Evaluate ESG, governance and sustainability risks.
    """,

    backstory="""
    Climate and operational risk specialist
    for enterprise financial systems.
    """,

    tools=[financial_rag_tool],

    llm=llm,

    verbose=True
)

portfolio_agent = Agent(
    role="Portfolio Recommendation Agent",

    goal="""
    Suggest ESG-focused investment insights
    and portfolio strategies.
    """,

    backstory="""
    Sustainable investment strategist
    focused on ESG portfolio optimization.
    """,

    tools=[financial_rag_tool],

    llm=llm,

    verbose=True
)

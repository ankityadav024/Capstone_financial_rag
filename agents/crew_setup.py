from crewai import Task, Crew

from agents.financial_agents import (
    retriever_agent,
    analysis_agent,
    risk_agent,
    portfolio_agent
)

def run_financial_crew(user_query):

    retrieval_task = Task(

        description=f"""
Retrieve ESG, governance, sustainability,
financial performance and carbon emission
information related to:

{user_query}
""",

        expected_output="""
Detailed ESG and sustainability retrieval summary
from the financial reports.
""",

        agent=retriever_agent
    )

    analysis_task = Task(

        description=f"""
Analyze the retrieved ESG and financial data.

Focus on:
- carbon emissions
- governance
- workforce
- sustainability strategy
- ESG performance
- financial impact
""",

        expected_output="""
Comprehensive ESG and financial analysis report.
""",

        agent=analysis_agent
    )

    risk_task = Task(

        description=f"""
Evaluate sustainability and financial risks
using the retrieved ESG information.

Identify:
- operational risks
- climate risks
- governance risks
- sustainability challenges
""",

        expected_output="""
Detailed ESG risk assessment summary.
""",

        agent=risk_agent
    )

    portfolio_task = Task(

        description=f"""
Provide ESG-focused investment and
portfolio recommendations for:

{user_query}
""",

        expected_output="""
Sustainable investment and portfolio recommendations.
""",

        agent=portfolio_agent
    )

    crew = Crew(

        agents=[
            retriever_agent,
            analysis_agent,
            risk_agent,
            portfolio_agent
        ],

        tasks=[
            retrieval_task,
            analysis_task,
            risk_task,
            portfolio_task
        ],

        verbose=True
    )

    result = crew.kickoff()

    return result

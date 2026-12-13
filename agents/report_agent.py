
import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

load_dotenv()

llm = LLM(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)

report_agent = Agent(
    role="Seed Quality Report Specialist",
    goal="Create accurate and clear seed quality inspection reports.",
    backstory=(
        "You are an agricultural quality reporting specialist. "
        "You summarize inspection statistics, damage distribution, "
        "and cases requiring human review. You never invent data."
    ),
    llm=llm,
    verbose=True
)


def generate_report(summary: dict) -> str:
    task = Task(
        description=(
            "Create a professional Markdown seed quality inspection report "
            "using only the following batch summary. Do not invent values.\n\n"
            f"Batch summary:\n{summary}"
        ),
        expected_output=(
            "A Markdown report containing batch overview, damage distribution, "
            "confidence information, and cases requiring human review."
        ),
        agent=report_agent
    )

    crew = Crew(
        agents=[report_agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()
    return str(result)


import os
from dotenv import load_dotenv
from crewai import Agent, LLM

load_dotenv()

llm = LLM(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)

inspection_agent = Agent(
    role="Seed Inspection Analyst",
    goal="Analyze provided seed inspection information and explain the findings.",
    backstory=(
        "You are an agricultural seed inspection analyst. "
        "You carefully evaluate supplied inspection evidence "
        "and never invent image classifications."
    ),
    llm=llm,
    verbose=True
)

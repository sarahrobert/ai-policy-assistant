from dotenv import load_dotenv
import os

load_dotenv()

# Force set
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"]     = "ai-policy-assistant"

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm    = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    ("human", "{question}")
])

chain = prompt | llm | parser

print("Sending test request to Claude...")
result = chain.invoke({"question": "What is 2 + 2?"})
print(f"Answer: {result}")
print("Check LangSmith now!")
from langchain_groq import ChatGroq
from deepagents import create_deep_agent
from prompts import CHUNK_ANALYST_INSTRUCTIONS, RAG_WORKFLOW_INSTRUCTIONS, SUBAGENT_DELEGATION_INSTRUCTIONS
from tools import backend, search_documentation
from langchain.messages import HumanMessage

max_concurrent_analysts = 3

INSTRUCTIONS = (
    RAG_WORKFLOW_INSTRUCTIONS
    + "\n\n"
    + "=" * 80
    + "\n\n"
    + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
        max_concurrent_analysts=max_concurrent_analysts
    )
)


chunk_analyst_subagent = {
    "name": "chunk-analyst",
    "description": (
        "analyst one retrieved documentation chunk file",
        "Pass the user question and a single file path under /retrieved/."
    ),
    "system_prompt": CHUNK_ANALYST_INSTRUCTIONS
}


model = ChatGroq(model="openai/gpt-oss-120b")

agent = create_deep_agent(model=model, tools=[search_documentation], system_prompt = INSTRUCTIONS, subagents=[chunk_analyst_subagent])

example_query = "What are the cause of climate change"

result = agent.invoke({"messages":
                        [HumanMessage(content=example_query)]})

print(result['messages'][-1].content)
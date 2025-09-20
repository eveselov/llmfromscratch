# %% Logging

# Enable detailed logging
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# %% Check Versions
import sys
import crewai
print(f"Python version: {sys.version}")
print(f"CrewAI version: {crewai.__version__}")
try:
    import pydantic
    print(f"✅ Pydantic version: {pydantic.__version__}")
except ImportError:
    print("❌ Pydantic not installed")

# %% Setup and Environment
import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set your API key to os.environ["OPENAI_API_KEY"] to direct the agents to OpenAi provider.
# CrewAI defaults to OpenAI when it finds OPENAI_API_KEY in your environment variables.
# Or you could check if it exists first:
crew_api_key = os.getenv("CREW_AI_KEY")
if crew_api_key:
    os.environ["OPENAI_API_KEY"] = crew_api_key
else:
    print("CREW_AI_KEY environment variable not found!")

# Verify API key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    print(f"✅ API key loaded: {api_key[:10]}...")
else:
    print("❌ No API key found!")
    exit()

# %% Specify the model parameters

# Installation Commands
# pip install langchain-openai
# pip install langchain-anthropic
# pip install langchain-google-genai
# pip install langchain-groq

from langchain_openai import ChatOpenAI
openai_llm = ChatOpenAI(
    model="gpt-4o-mini",  # or "gpt-4", "gpt-3.5-turbo"
    temperature=0.7,
    api_key=os.getenv("OPENAI_API_KEY")
)

# Use llm parameter in Agent definition:
# llm=openai_llm

# %% Test 1: Create and Test Single Agent
print("=== Creating Research Agent ===")

researcher = Agent(
    role='Research Analyst',
    goal='Find and analyze information about given topics',
    backstory="""You are an experienced research analyst with a keen eye for detail. 
    You excel at finding reliable information and summarizing key insights.""",
    llm=openai_llm,
    verbose=True,
    allow_delegation=False
)

print(f"✅ Agent created: role={researcher.role} model={researcher.llm}")
print(f"Goal: {researcher.goal}")

# %% Test 2: Create Simple Task for Single Agent
print("=== Creating Simple Task ===")

simple_task = Task(
    description="""Write a brief summary about the importance of artificial intelligence 
    in modern business. Keep it to 3 key points.""",
    agent=researcher,
    expected_output="A list of 3 key points about AI in business"
)

print(f"✅ Task created for agent: {simple_task.agent.role}")
print(f"Task description: {simple_task.description[:50]}...")

# %% Test 3: Test Single Agent with Simple Task
print("=== Testing Single Agent ===")

# Create a minimal crew with just one agent and one task
test_crew = Crew(
    agents=[researcher],
    tasks=[simple_task],
    process=Process.sequential,
    verbose=True
)

print("🚀 Running single agent test...")
single_result = test_crew.kickoff()
print("=== SINGLE AGENT RESULT ===")
print(single_result)

# %% Test 3a: Print logging
# Check if usage info is available
if hasattr(test_crew, 'usage_metrics'):
    print(f"📊 Usage Metrics: {test_crew.usage_metrics}")
else:
    print("Usage Metrics: Not available")

# %% Test 4: Create Second Agent
print("=== Creating Writer Agent ===")

writer = Agent(
    role='Content Writer',
    goal='Create engaging and informative content based on research',
    backstory="""You are a skilled content writer who excels at transforming 
    research into clear, engaging articles that readers love.""",
    verbose=True,
    allow_delegation=False
)

print(f"✅ Second agent created: {writer.role}")

# %% Test 5: Create Task for Second Agent
print("=== Creating Writing Task ===")

writing_task = Task(
    description="""Based on the research about AI in business, write a short 
    engaging paragraph that explains why businesses should care about AI. 
    Make it conversational and easy to understand.""",
    agent=writer,
    expected_output="An engaging paragraph about AI for business audiences"
)

print(f"✅ Writing task created for: {writing_task.agent.role}")

# %% Test 6: Test Multi-Agent Workflow
print("=== Testing Multi-Agent Workflow ===")

# Create full crew with both agents
full_crew = Crew(
    agents=[researcher, writer],
    tasks=[simple_task, writing_task],  # Tasks will run in sequence by default
    verbose=True
)

print("🚀 Running multi-agent workflow...")
multi_result = full_crew.kickoff()
print("=== MULTI-AGENT RESULT ===")
print(multi_result)

# %% Test 6a: Print logging
# Check if usage info is available
if hasattr(full_crew, 'usage_metrics'):
    print(f"📊 Usage Metrics: {full_crew.usage_metrics}")
else:
    print("Usage Metrics: Not available")

# %% Test 7: Analyze Results
print("=== Result Analysis ===")

print(f"Single agent result length: {len(str(single_result))} characters")
print(f"Multi-agent result length: {len(str(multi_result))} characters")

print("\n=== Comparison ===")
print("Single Agent Output:")
print("-" * 50)
print(single_result)
print("\nMulti-Agent Output:")
print("-" * 50)
print(multi_result)

# %% Test 8: Experiment with Agent Parameters
print("=== Experimenting with Agent Variations ===")

# Try a more creative researcher
creative_researcher = Agent(
    role='Creative Research Analyst',
    goal='Find innovative and surprising insights about topics',
    backstory="""You are a creative thinker who looks for unique angles and 
    surprising connections that others might miss. You love finding the unexpected.""",
    verbose=True,
    allow_delegation=False
)

creative_task = Task(
    description="""Find 3 surprising or unconventional ways that AI is being 
    used in business that most people don't know about.""",
    agent=creative_researcher,
    expected_output="3 surprising AI business applications with brief explanations"
)

creative_crew = Crew(
    agents=[creative_researcher],
    tasks=[creative_task],
    verbose=True
)

print("🚀 Testing creative variation...")
creative_result = creative_crew.kickoff()
print("=== CREATIVE AGENT RESULT ===")
print(creative_result)

# %% Test 8a: Print logging
# Check if usage info is available
if hasattr(creative_crew, 'usage_metrics'):
    print(f"📊 Usage Metrics: {creative_crew.usage_metrics}")
else:
    print("Usage Metrics: Not available")

# %%

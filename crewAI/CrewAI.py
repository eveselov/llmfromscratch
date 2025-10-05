import os
from crewai import Agent, Task, Crew, Process

# Set your API key (or use environment variable)
# Or you could check if it exists first:
crew_api_key = os.getenv("CREW_AI_KEY")
if crew_api_key:
    os.environ["OPENAI_API_KEY"] = crew_api_key
else:
    print("CREW_AI_KEY environment variable not found!")
    exit()

# Define your agents
researcher = Agent(
    role='Research Analyst',
    goal='Find and analyze information about given topics',
    backstory="""You are an experienced research analyst with a keen eye for detail. 
    You excel at finding reliable information and summarizing key insights.""",
    verbose=True,
    allow_delegation=False
)

writer = Agent(
    role='Content Writer',
    goal='Create engaging and informative content based on research',
    backstory="""You are a skilled content writer who excels at transforming 
    research into clear, engaging articles that readers love.""",
    verbose=True,
    allow_delegation=False
)

# Define your tasks
research_task = Task(
    description="""Research the latest trends in artificial intelligence for 2025. 
    Focus on practical applications and business impacts.""",
    agent=researcher,
    expected_output="A detailed research report with key findings and trends"
)

writing_task = Task(
    description="""Based on the research provided, write an engaging blog post about 
    AI trends for 2025. Make it accessible to business professionals.""",
    agent=writer,
    expected_output="A well-structured 500-word blog post"
)

# Create your crew
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True
)

# Execute the crew
result = crew.kickoff()
print("Final Result:")
print(result)
# JobSearchCrewTest.py
#
# Used to debug JonSearchCrew.py incrementally

# %% Importing Dependencies

import os
from datetime import datetime, timedelta
from typing import List, Dict, Any
import json
import time
import requests
from dataclasses import dataclass
from pathlib import Path

from crewai import Agent, Task, Crew, Process
from crewai_tools import WebsiteSearchTool, FileReadTool, FileWriterTool
from langchain.llms import OpenAI
from langchain_community.tools import DuckDuckGoSearchRun

# %% Configer OpenAI connection

# Make sure to set your OpenAI API key
os.environ["OPENAI_API_KEY"] = os.getenv("CREW_AI_KEY")

# %% Configuration and Data Models

@dataclass
class JobSeekerProfile:
    name: str
    email: str
    phone: str
    skills: List[str]
    experience_years: int
    preferred_locations: List[str]
    preferred_roles: List[str]
    salary_range: tuple
    remote_preference: str  # "remote", "hybrid", "on-site", "flexible"
    resume_path: str
    cover_letter_template: str

@dataclass
class JobListing:
    title: str
    company: str
    location: str
    description: str
    requirements: str
    url: str
    salary: str
    posted_date: str
    relevance_score: float
    applied: bool = False

# Custom Tools
class JobBoardSearchTool:
    """Custom tool for searching job boards"""
    
    def __init__(self):
        self.search_engine = DuckDuckGoSearchRun()
    
    def search_jobs(self, query: str, location: str = "") -> List[Dict]:
        """Search for jobs using various job boards"""
        search_queries = [
            f"{query} jobs {location} site:linkedin.com/jobs",
            f"{query} jobs {location} site:indeed.com",
            f"{query} jobs {location} site:glassdoor.com",
            f"{query} jobs {location} site:monster.com"
        ]
        
        results = []
        for search_query in search_queries:
            try:
                search_results = self.search_engine.run(search_query)
                # Parse and structure the results
                # This is simplified - you'd want more robust parsing
                results.extend(self._parse_search_results(search_results))
                time.sleep(1)  # Rate limiting
            except Exception as e:
                print(f"Search error: {e}")
                continue
        
        return results
    
    def _parse_search_results(self, raw_results: str) -> List[Dict]:
        """Parse raw search results into structured job data"""
        # This is a simplified parser - in practice, you'd want more sophisticated parsing
        # potentially using BeautifulSoup or specialized job board APIs
        jobs = []
        # Add your parsing logic here
        return jobs

class ApplicationTracker:
    """Tool for tracking job applications"""
    
    def __init__(self, db_path: str = "applications.json"):
        self.db_path = db_path
        self.applications = self._load_applications()
    
    def _load_applications(self) -> List[Dict]:
        """Load existing applications from file"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                return json.load(f)
        return []
    
    def save_application(self, job_listing: JobListing, application_data: Dict):
        """Save a new job application"""
        application = {
            "job_title": job_listing.title,
            "company": job_listing.company,
            "url": job_listing.url,
            "applied_date": datetime.now().isoformat(),
            "status": "applied",
            "application_data": application_data
        }
        self.applications.append(application)
        self._save_applications()
    
    def update_application_status(self, job_url: str, status: str, notes: str = ""):
        """Update the status of an application"""
        for app in self.applications:
            if app["url"] == job_url:
                app["status"] = status
                app["last_updated"] = datetime.now().isoformat()
                if notes:
                    app["notes"] = notes
                break
        self._save_applications()
    
    def _save_applications(self):
        """Save applications to file"""
        with open(self.db_path, 'w') as f:
            json.dump(self.applications, f, indent=2)

# %% Creating JobScoutAgent

def create_job_scout_agent(job_search_tool: JobBoardSearchTool) -> Agent:
    """Agent responsible for finding relevant job postings"""
    return Agent(
        role="Job Scout",
        goal="Find relevant job postings that match the job seeker's profile and preferences",
        backstory="""You are an experienced recruiter who knows how to find the best job 
        opportunities across various platforms. You understand job market trends and can 
        identify positions that align with a candidate's skills and career goals.""",
        tools=[job_search_tool],
        verbose=True,
        allow_delegation=False
    )

# %% Creating JobAnalystAgent

def create_job_analyst_agent() -> Agent:
    """Agent responsible for analyzing and scoring job postings"""
    return Agent(
        role="Job Analyst",
        goal="Analyze job postings and score them based on relevance to the job seeker's profile",
        backstory="""You are a career counselor with expertise in matching candidates 
        to job opportunities. You can analyze job requirements and determine how well 
        they align with a candidate's background and preferences.""",
        verbose=True,
        allow_delegation=False
    )

# %% Creating ApplicationWriterAgent

def create_application_writer_agent() -> Agent:
    """Agent responsible for generating job applications"""
    return Agent(
        role="Application Writer",
        goal="Create tailored cover letters and application materials for each job opportunity",
        backstory="""You are a professional resume writer and career coach who excels 
        at creating compelling, personalized application materials that highlight a 
        candidate's strengths and address specific job requirements.""",
        tools=[FileReadTool(), FileWriterTool()],
        verbose=True,
        allow_delegation=False
    )

# %% Creating ApplicationManagerAgent

def create_application_manager_agent(tracker: ApplicationTracker) -> Agent:
    """Agent responsible for managing applications and follow-ups"""
    return Agent(
        role="Application Manager",
        goal="Submit applications and track their status, managing follow-ups when appropriate",
        backstory="""You are an organized professional assistant who manages job 
        application processes efficiently. You keep track of all applications and 
        ensure proper follow-up timing.""",
        tools=[tracker],
        verbose=True,
        allow_delegation=False
    )

# %% Defining Task for Job Search

def create_job_search_task(scout_agent: Agent, profile: JobSeekerProfile) -> Task:
    """Task for searching job postings"""
    return Task(
        description=f"""Search for job postings that match this profile:
        - Roles: {', '.join(profile.preferred_roles)}
        - Skills: {', '.join(profile.skills)}
        - Locations: {', '.join(profile.preferred_locations)}
        - Experience: {profile.experience_years} years
        - Remote preference: {profile.remote_preference}
        
        Find at least 10 relevant job postings from various job boards.
        Focus on recently posted positions (within the last 7 days).
        """,
        agent=scout_agent,
        expected_output="A list of job postings with details including title, company, location, description, requirements, and URL"
    )

# %% Defining Task for Job Analysis

def create_job_analysis_task(analyst_agent: Agent, profile: JobSeekerProfile) -> Task:
    """Task for analyzing job postings"""
    return Task(
        description=f"""Analyze the job postings found by the Job Scout and score them based on:
        1. Skill match percentage (how many required skills match the candidate's skills)
        2. Experience level alignment
        3. Location preference match
        4. Salary alignment (if specified)
        5. Company culture fit potential
        
        Candidate profile:
        - Skills: {', '.join(profile.skills)}
        - Experience: {profile.experience_years} years
        - Preferred locations: {', '.join(profile.preferred_locations)}
        - Salary range: ${profile.salary_range[0]:,} - ${profile.salary_range[1]:,}
        
        Score each job from 0-100 and rank them by relevance.
        Select the top 5 jobs for application.
        """,
        agent=analyst_agent,
        expected_output="Ranked list of top 5 job opportunities with relevance scores and reasoning"
    )

# %% Defining Task for Application Writing

def create_application_writing_task(writer_agent: Agent, profile: JobSeekerProfile) -> Task:
    """Task for writing job applications"""
    return Task(
        description=f"""For each of the top-ranked job opportunities, create:
        1. A tailored cover letter that addresses specific job requirements
        2. An application email/message
        3. Any additional materials requested
        
        Use this candidate information:
        - Name: {profile.name}
        - Email: {profile.email}
        - Phone: {profile.phone}
        - Resume path: {profile.resume_path}
        - Cover letter template: {profile.cover_letter_template}
        
        Ensure each application is personalized and highlights relevant experience.
        """,
        agent=writer_agent,
        expected_output="Customized application materials for each selected job opportunity"
    )

# %% Defining Task for Application Submission

def create_application_submission_task(manager_agent: Agent) -> Task:
    """Task for submitting applications"""
    return Task(
        description="""Submit the prepared applications through appropriate channels:
        1. Save application materials to files
        2. Record application details in the tracking system
        3. Set up follow-up reminders
        4. Log submission timestamp and method
        
        Note: Actual automated submission should be done carefully and in compliance 
        with job board terms of service. Consider manual review before submission.
        """,
        agent=manager_agent,
        expected_output="Confirmation of application submissions with tracking information"
    )

# %% Defining Job Search Crew

# Main Job Search Crew
class JobSearchCrew:
    def __init__(self, profile: JobSeekerProfile):
        self.profile = profile
        self.job_search_tool = JobBoardSearchTool()
        self.application_tracker = ApplicationTracker()
        
        # Create agents
        self.job_scout = create_job_scout_agent(self.job_search_tool)
        self.job_analyst = create_job_analyst_agent()
        self.application_writer = create_application_writer_agent()
        self.application_manager = create_application_manager_agent(self.application_tracker)
        
        # Create tasks
        self.search_task = create_job_search_task(self.job_scout, self.profile)
        self.analysis_task = create_job_analysis_task(self.job_analyst, self.profile)
        self.writing_task = create_application_writing_task(self.application_writer, self.profile)
        self.submission_task = create_application_submission_task(self.application_manager)
        
        # Create crew
        self.crew = Crew(
            agents=[self.job_scout, self.job_analyst, self.application_writer, self.application_manager],
            tasks=[self.search_task, self.analysis_task, self.writing_task, self.submission_task],
            process=Process.sequential,
            verbose=True
        )
    
    def run_job_search(self):
        """Execute the complete job search process"""
        print(f"Starting automated job search for {self.profile.name}...")
        result = self.crew.kickoff()
        return result
    
    def schedule_regular_searches(self, interval_days: int = 1):
        """Schedule regular job searches"""
        print(f"Scheduling job searches every {interval_days} days...")
        # In a production system, you'd use a proper scheduler like Celery or APScheduler
        while True:
            try:
                self.run_job_search()
                print(f"Job search completed. Next search in {interval_days} days.")
                time.sleep(interval_days * 24 * 60 * 60)  # Sleep for specified days
            except Exception as e:
                print(f"Error during job search: {e}")
                time.sleep(60 * 60)  # Wait 1 hour before retrying

# %% Defining Job Seaker Profile

profile = JobSeekerProfile(
    name="John Doe",
    email="john.doe@email.com",
    phone="+1-555-0123",
    skills=["Python", "Machine Learning", "SQL", "AWS", "Docker", "React"],
    experience_years=5,
    preferred_locations=["San Francisco", "Remote", "New York"],
    preferred_roles=["Senior Software Engineer", "ML Engineer", "Full Stack Developer"],
    salary_range=(120000, 180000),
    remote_preference="hybrid",
    resume_path="./resume.pdf",
    cover_letter_template="""
    Dear Hiring Manager,
    
    I am writing to express my interest in the {job_title} position at {company_name}.
    With {experience_years} years of experience in software development and a strong 
    background in {relevant_skills}, I am excited about the opportunity to contribute 
    to your team.
    
    [Customized content based on job requirements will be inserted here]
    
    I look forward to hearing from you.
    
    Best regards,
    {name}
    """
)

# %% Create Scout Agent

job_search_tool = JobBoardSearchTool()

job_scout = create_job_scout_agent(job_search_tool)

# Create tasks
search_task = create_job_search_task(job_scout, profile)

# Create crew
search_crew = Crew(
    agents=[job_scout],
    tasks=[search_task],
    process=Process.sequential,
    verbose=True
)

print(f"Starting Job Scout...")
result = search_crew.kickoff()
print(result)

# %% Create Scout Agent

# Create agents
job_analyst = create_job_analyst_agent()

# Create tasks
analysis_task = create_job_analysis_task(job_analyst, profile)

# Create crew
analyst_crew = Crew(
    agents=[job_analyst],
    tasks=[analysis_task],
    process=Process.sequential,
    verbose=True
)

# %% Create Scout Agent

# Create agents
application_writer = create_application_writer_agent()

# Create tasks
writing_task = create_application_writing_task(application_writer, profile)

# Create crew
application_crew = Crew(
    agents=[application_writer],
    tasks=[writing_task],
    process=Process.sequential,
    verbose=True
)

# %% Create Scout Agent

application_tracker = ApplicationTracker()

# Create agents
application_manager = create_application_manager_agent(application_tracker)

# Create tasks
submission_task = create_application_submission_task(application_manager)

# Create crew
application_crew = Crew(
    agents=[application_manager],
    tasks=[submission_task],
    process=Process.sequential,
    verbose=True
)

# %% Run Job Search
    
job_crew = JobSearchCrew(profile)

# Run a single job search
result = job_crew.run_job_search()
print("Job search completed:", result)

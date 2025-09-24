# job_search_crew.py

# Created by this prompt to Claude:
# I am making first steps in working with agents using CrewAI. Could you please give me a prototype 
# for agent-based system for the following scenario. 
# For a person who recently lost a job and is seeking for new employment. 
# The system should regularly browse internet for job offerings, 
# choose the ones relevant to the person's skills and preferences, generate applications, 
# submit them, monitor for responses.

# System description by Claude:
# Key Components:
# 1. Data Models
#    - JobSeekerProfile: Stores user preferences, skills, and contact info
#    - JobListing: Represents individual job opportunities
#    - Custom tools for job searching and application tracking
#
# 2. Four Specialized Agents
#    - Job Scout: Searches job boards for relevant positions
#    - Job Analyst: Analyzes and scores job postings for relevance
#    - Application Writer: Creates tailored cover letters and applications
#    - Application Manager: Handles submission and tracking
# 3. Automated Workflow. The system follows a sequential process:
#    - Search for jobs matching the profile
#    - Analyze and rank opportunities
#    - Generate customized applications
#    - Submit applications and track status
# Key Features:
#    - Multi-platform searching: Searches LinkedIn, Indeed, Glassdoor, Monster
#    - Intelligent scoring: Ranks jobs based on skill match, location, salary
#    - Personalized applications: Tailors cover letters to each job
#    - Application tracking: Maintains a database of all applications
#    - Scheduled searches: Can run automatically at regular intervals
# Important Considerations:
#    1. Ethics & Compliance:
#       - Always respect job board terms of service
#       - Consider manual review before auto-submitting applications
#       - Some platforms prohibit automated applications
#    2. API Keys Required:
#       - OpenAI API key for LLM functionality
#       - Consider job board APIs for better data access
#    3. Customization Needed:
#       - Implement proper HTML parsing for job board results
#       - Add specific job board API integrations
#       - Enhance application submission mechanisms
#    4. Rate Limiting:
#       - The code includes basic rate limiting
#       - Adjust based on each platform's requirements
# Getting Started:
#    1. Install dependencies
#    2. Set your OpenAI API key
#    3. Customize the JobSeekerProfile with your details
#    4. Run the system with python JobSearchCrew.py
# Dependencies:
#    - pip install crewai crewai-tools langchain langchain-community openai requests beautifulsoup4
#    - pip install duckduckgo-search
# This is a solid foundation that you can extend with more sophisticated parsing, additional job boards, 
# email integration, and more advanced application tracking features.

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

# Configuration and Data Models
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

# Agents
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

# Tasks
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

# Example usage and configuration
def main():
    # Example job seeker profile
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
    
    # Create and run the job search crew
    job_crew = JobSearchCrew(profile)
    
    # Run a single job search
    result = job_crew.run_job_search()
    print("Job search completed:", result)
    
    # Uncomment to run scheduled searches
    # job_crew.schedule_regular_searches(interval_days=2)

if __name__ == "__main__":
    # Make sure to set your OpenAI API key
    os.environ["OPENAI_API_KEY"] = os.getenv("CREW_AI_KEY")

    # Start the system
    main()
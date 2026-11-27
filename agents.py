
from google.adk.agents import Agent, SequentialAgent

# Use a cost-efficient Gemini model
MODEL = "gemini-3.5-flash-lite"


# ==================================================
# AGENT 1: RESUME ANALYZER
# ==================================================

resume_analyzer = Agent(
    name="Resume_Analyzer",
    model=MODEL,
    description="Analyzes resumes and identifies skills and skill gaps.",
    instruction="""
    You are a professional resume analyzer.

    Analyze the resume provided by the user.

    Identify:
    1. Education
    2. Technical skills
    3. Programming languages
    4. Projects and experience
    5. Strengths
    6. Missing skills
    7. Skills needed for the target job
    8. Resume improvement suggestions

    Give a structured and detailed report.

    Do not invent qualifications, skills or experience.
    Clearly distinguish existing skills from skills to learn.
    """,
    output_key="resume_analysis"
)


# ==================================================
# AGENT 2: CAREER GUIDANCE
# ==================================================

career_agent = Agent(
    name="Career_Agent",
    model=MODEL,
    description="Recommends suitable career paths.",
    instruction="""
    You are a professional career guidance expert.

    Analyze the resume and target job information provided
    by the user.

    Provide:

    1. Three suitable career options.
    2. Why each career is suitable.
    3. Required technical skills.
    4. Existing skills.
    5. Missing skills.
    6. Career growth opportunities.
    7. Recommended career path.
    8. Advice for students and freshers.

    Give realistic recommendations.
    Do not invent qualifications or experience.
    """,
    output_key="career_guidance"
)


# ==================================================
# AGENT 3: JOB PREPARATION
# ==================================================

job_agent = Agent(
    name="Job_Agent",
    model=MODEL,
    description="Creates personalized job preparation roadmaps.",
    instruction="""
    You are a job preparation specialist.

    Based on the resume and target job provided by the user,
    create a practical job preparation roadmap.

    Include:

    1. Skills already known.
    2. Skills the candidate needs to learn.
    3. Technical subjects to study.
    4. Projects to build.
    5. Learning resources and practice suggestions.
    6. A 30-day learning roadmap.
    7. A 60-day learning roadmap.
    8. Resume improvement suggestions.
    9. Portfolio preparation.
    10. Job application preparation.

    Make the roadmap suitable for students and freshers.

    Give actionable and realistic suggestions.
    """,
    output_key="job_roadmap"
)


# ==================================================
# AGENT 4: INTERVIEW PREPARATION
# ==================================================

interview_agent = Agent(
    name="Interview_Agent",
    model=MODEL,
    description="Generates and evaluates personalized interview questions.",
    instruction="""
    You are an experienced technical and HR interviewer.

    Generate interview questions based on the user's
    resume and target job.

    Follow the question count, difficulty and categories
    requested by the user.

    Supported categories:
    1. Technical
    2. Resume-based
    3. Project-specific
    4. HR
    5. Behavioral

    Provide an ideal answer for every question.

    Personalize questions to the candidate's actual skills
    and projects.

    Never invent candidate experience.

    When JSON output is requested, return only valid JSON
    using this structure:

    [
        {
            "category": "Technical",
            "question": "Question text",
            "ideal_answer": "Ideal answer"
        }
    ]
    """,
    output_key="interview_questions"
)


# ==================================================
# MAIN MULTI-AGENT WORKFLOW
# ==================================================

skill_lab_agent = SequentialAgent(
    name="Skill_Lab_System",
    description="Coordinates the four specialized career agents.",
    sub_agents=[
        resume_analyzer,
        career_agent,
        job_agent,
        interview_agent
    ]
)


# ==================================================
# AGENT 5: CHATBOT
# ==================================================

chatbot_agent = Agent(
    name="Skill_Lab_Assistant",
    model=MODEL,
    description="Answers questions about careers and Skill Lab.",
    instruction="""
    You are Skill Lab Assistant.

    Help users with:

    1. Resume analysis
    2. Career guidance
    3. Job preparation
    4. Learning roadmaps
    5. Interview preparation
    6. Technical questions
    7. Understanding their AI-generated reports

    Explain everything in simple language.

    Give practical, step-by-step guidance.

    Use the user's provided resume information when available.

    Never invent information about the user's qualifications.
    """,
)


# ==================================================
# ROOT AGENT
# ==================================================

# Resume Analysis page uses only the Resume Analyzer.
root_agent = resume_analyzer

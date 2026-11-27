
import os
import io
import json
import re
import asyncio
from pathlib import Path

import streamlit as st
import fitz
from dotenv import load_dotenv

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Preformatted
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from xml.sax.saxutils import escape


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()


# Import agents after loading API key
from agents import (
    root_agent,
    resume_analyzer,
    career_agent,
    job_agent,
    interview_agent,
    chatbot_agent,
    skill_lab_agent
)


st.set_page_config(
    page_title="Skill Lab",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>

.main-header {
    font-size: 38px;
    font-weight: bold;
    color: #6C63FF;
}

.sub-header {
    color: #888888;
    font-size: 16px;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. AGENT EXECUTION WITH RETRIES
# ============================================================

async def execute_agent(agent, prompt, max_retries=3):

    last_error = None

    for attempt in range(max_retries):

        try:

            session_service = InMemorySessionService()

            runner = Runner(
                agent=agent,
                app_name="skill_lab",
                session_service=session_service
            )

            session = await session_service.create_session(
                app_name="skill_lab",
                user_id="skill_lab_user"
            )

            message = types.Content(
                role="user",
                parts=[types.Part(text=prompt)]
            )

            responses = []

            async for event in runner.run_async(
                user_id="skill_lab_user",
                session_id=session.id,
                new_message=message
            ):

                if event.is_final_response() and event.content:

                    for part in event.content.parts:

                        if part.text:
                            responses.append(part.text)

            result = "\n".join(responses).strip()

            if not result:
                raise ValueError(
                    "The AI agent returned an empty response."
                )

            return result

        except Exception as error:

            last_error = error

            error_message = str(error).lower()

            temporary_error = any(
                term in error_message
                for term in [
                    "503",
                    "unavailable",
                    "high demand",
                    "429",
                    "resource exhausted",
                    "rate limit",
                    "overloaded"
                ]
            )

            if temporary_error and attempt < max_retries - 1:

                wait_time = 2 ** (attempt + 1)

                await asyncio.sleep(wait_time)

                continue

            raise

    raise last_error


def run_agent(agent, prompt):

    return asyncio.run(
        execute_agent(agent, prompt)
    )


# ============================================================
# 4. RESUME EXTRACTION
# ============================================================

def extract_resume(uploaded_file):

    if uploaded_file is None:
        return ""

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):

        document = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        try:

            text = "\n".join(
                page.get_text() for page in document
            )

        finally:
            document.close()

        return text

    elif filename.endswith(".txt"):

        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="replace"
        )

    return ""


# ============================================================
# 5. PDF GENERATION
# ============================================================

def create_pdf(title, report_text):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    content = [

        Paragraph(
            escape(title),
            styles["Title"]
        ),

        Spacer(1, 20),

        Preformatted(
            report_text,
            styles["Code"]
        )

    ]

    document.build(content)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# 6. SESSION STATE
# ============================================================

defaults = {

    "results": {},

    "resume_text": "",

    "target_job": "",

    "chat_history": [],

    "interview_questions": [],

    "interview_answers": {},

    "interview_feedback": {},

    "interview_index": 0,

    "interview_settings": {}

}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "# 🎓 SKILL LAB"
)

st.sidebar.caption(
    "AI Career Development Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(

    "NAVIGATION",

    [
        "Dashboard",
        "Resume Analysis",
        "Career Guidance",
        "Job Preparation",
        "Interview Preparation",
        "AI Chatbot"
    ]

)

st.sidebar.divider()

st.sidebar.subheader("Your AI Team")

st.sidebar.markdown("""
📄 Resume Analyzer

🎯 Career Agent

💼 Job Agent

🎤 Interview Agent

🤖 Chatbot Assistant
""")

st.sidebar.divider()

if st.session_state.resume_text:

    st.sidebar.success("Resume uploaded and saved in this session.")

else:

    st.sidebar.info("Upload your resume to get started.")


# ============================================================
# 8. MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-header">🎓 Skill Lab</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Understand your skills. Discover your career. '
    'Prepare for your dream job.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 9. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.header("Welcome to Skill Lab! 👋")

    st.write(
        "Your personal AI-powered career development platform. "
        "Analyze your resume, discover career opportunities "
        "and prepare for interviews."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "AI Agents",
        "5"
    )

    col2.metric(
        "Resume Status",
        "Analyzed" if st.session_state.results.get("full_report")
        else "Pending"
    )

    col3.metric(
        "Interview Questions",
        len(st.session_state.interview_questions)
    )

    col4.metric(
        "Answers Evaluated",
        len(st.session_state.interview_feedback)
    )

    st.divider()

    st.subheader("Explore Your Career Tools")

    col1, col2 = st.columns(2)

    with col1:

        st.info("""
        📄 **Resume Analysis**

        Discover your skills, strengths, weaknesses
        and missing skills.
        """)

        st.info("""
        🎯 **Career Guidance**

        Explore suitable career opportunities
        based on your resume.
        """)

        st.info("""
        💼 **Job Preparation**

        Get a personalized learning roadmap.
        """)

    with col2:

        st.info("""
        🎤 **Interview Preparation**

        Practice personalized interview questions
        and receive AI feedback.
        """)

        st.info("""
        🤖 **AI Chatbot**

        Ask questions and get help whenever
        you need assistance.
        """)

    st.divider()

    st.subheader("Getting Started")

    st.write("1. Upload your resume.")
    st.write("2. Analyze your skills.")
    st.write("3. Explore recommended careers.")
    st.write("4. Follow your job preparation roadmap.")
    st.write("5. Practice mock interviews.")

    st.success(
        "Start with Resume Analysis from the sidebar."
    )


# ============================================================
# 10. RESUME ANALYSIS
# ============================================================

elif page == "Resume Analysis":

    st.header("📄 Resume Analyzer")

    st.write(
        "Upload your resume as a PDF or TXT file, "
        "or paste your resume text below."
    )

    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "txt"],
        key="resume_upload"
    )

    pasted_resume = st.text_area(
        "Or paste resume text here",
        height=180,
        placeholder="Paste your complete resume here..."
    )

    target_job = st.text_input(
        "What job are you preparing for?",
        value=st.session_state.target_job,
        placeholder="Example: Python Developer"
    )

    if st.button(
        "🔍 Analyze My Resume",
        type="primary",
        use_container_width=False
    ):

        try:

            if pasted_resume.strip():

                resume = pasted_resume.strip()

            elif uploaded_file:

                resume = extract_resume(uploaded_file)

            else:

                resume = ""

            if not resume.strip():

                st.warning(
                    "Please upload a readable PDF/TXT resume "
                    "or paste your resume text."
                )

            elif len(resume.strip()) < 30:

                st.warning(
                    "The resume text seems too short. "
                    "Please provide more resume information."
                )

            else:

                prompt = f"""
                Analyze the following candidate resume.

                TARGET JOB:
                {target_job or "Suggest suitable career roles"}

                RESUME:
                {resume[:25000]}

                Provide a detailed structured report.

                SECTION 1: EDUCATION

                SECTION 2: TECHNICAL SKILLS

                SECTION 3: PROGRAMMING LANGUAGES

                SECTION 4: PROJECTS AND EXPERIENCE

                SECTION 5: STRENGTHS

                SECTION 6: SKILLS THE CANDIDATE NEEDS TO LEARN

                SECTION 7: SKILL GAPS FOR THE TARGET JOB

                SECTION 8: RESUME IMPROVEMENTS

                SECTION 9: RECOMMENDED NEXT STEPS

                Do not invent qualifications or experience.

                Clearly distinguish existing skills from missing skills.

                If information is unavailable, mention that.
                """

                with st.spinner(
                    "Resume Analyzer is analyzing your resume..."
                ):

                    result = run_agent(
                        resume_analyzer,
                        prompt
                    )

                st.session_state.resume_text = resume

                st.session_state.target_job = target_job

                st.session_state.results = {

                    "full_report": result,

                    "resume_text": resume,

                    "target_job": target_job

                }

                # Clear previous dependent results

                for key in [
                    "career_guidance",
                    "job_roadmap"
                ]:

                    st.session_state.results.pop(key, None)

                st.session_state.interview_questions = []

                st.session_state.interview_answers = {}

                st.session_state.interview_feedback = {}

                st.session_state.interview_index = 0

                st.success(
                    "Resume analysis completed successfully!"
                )

        except Exception as error:

            st.error(
                f"Resume Analysis Error: {error}"
            )

            st.info(
                "If the error contains 503 or 429, "
                "Gemini may be temporarily unavailable "
                "or your API quota may have been reached."
            )

    # DISPLAY ANALYSIS

    if st.session_state.results.get("full_report"):

        st.divider()

        st.subheader("📊 Your Resume Analysis Report")

        report = st.session_state.results["full_report"]

        st.markdown(report)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(

                "⬇️ Download TXT Report",

                data=report,

                file_name="Skill_Lab_Resume_Report.txt",

                mime="text/plain"

            )

        with col2:

            st.download_button(

                "⬇️ Download PDF Report",

                data=create_pdf(
                    "Skill Lab Resume Report",
                    report
                ),

                file_name="Skill_Lab_Resume_Report.pdf",

                mime="application/pdf"

            )


# ============================================================
# 11. CAREER GUIDANCE
# ============================================================

elif page == "Career Guidance":

    st.header("🎯 Career Guidance Agent")

    if not st.session_state.resume_text:

        st.info(
            "Please analyze your resume first."
        )

    else:

        st.write(
            "Discover career opportunities that match "
            "your qualifications and interests."
        )

        if st.button(
            "Generate Career Recommendations",
            type="primary"
        ):

            prompt = f"""
            You are a professional career guidance expert.

            Candidate resume:

            {st.session_state.resume_text[:20000]}

            Target job:

            {st.session_state.target_job or "Not specified"}

            Previous resume analysis:

            {st.session_state.results.get("full_report", "")}

            Provide:

            1. Three suitable career options.
            2. Why each career is suitable.
            3. Skills required for each role.
            4. Skills the candidate already has.
            5. Skills the candidate needs to learn.
            6. Career growth opportunities.
            7. Recommended career path.
            8. Advice for students and freshers.

            Give realistic recommendations.
            Do not invent experience.
            """

            with st.spinner(
                "Career Agent is preparing recommendations..."
            ):

                try:

                    result = run_agent(
                        career_agent,
                        prompt
                    )

                    st.session_state.results[
                        "career_guidance"
                    ] = result

                    st.success(
                        "Career recommendations generated!"
                    )

                except Exception as error:

                    st.error(
                        f"Career Agent Error: {error}"
                    )

        if st.session_state.results.get("career_guidance"):

            st.divider()

            st.subheader("Your Career Recommendations")

            result = st.session_state.results[
                "career_guidance"
            ]

            st.markdown(result)

            st.download_button(
                "Download Career Report",
                data=result,
                file_name="Skill_Lab_Career_Report.txt",
                mime="text/plain"
            )


# ============================================================
# 12. JOB PREPARATION
# ============================================================

elif page == "Job Preparation":

    st.header("💼 Job Preparation Agent")

    if not st.session_state.resume_text:

        st.info(
            "Please analyze your resume first."
        )

    else:

        st.write(
            "Get a personalized roadmap to prepare "
            "for your target job."
        )

        if st.button(
            "Create My Learning Roadmap",
            type="primary"
        ):

            prompt = f"""
            You are a professional job preparation expert.

            Candidate resume:

            {st.session_state.resume_text[:20000]}

            Target job:

            {st.session_state.target_job or "Suggest a suitable job"}

            Resume analysis:

            {st.session_state.results.get("full_report", "")}

            Career guidance:

            {st.session_state.results.get("career_guidance", "Not generated yet")}

            Create a detailed job preparation roadmap.

            Include:

            1. Skills already known.
            2. Skills that need to be learned.
            3. Technical subjects to study.
            4. Programming concepts to practice.
            5. Projects to build.
            6. Learning resources and practice suggestions.
            7. A 30-day learning plan.
            8. A 60-day learning plan.
            9. Resume improvements.
            10. Portfolio preparation.
            11. Job application preparation.

            Make the roadmap practical for a student or fresher.

            Explain what to learn first and why.
            """

            with st.spinner(
                "Job Agent is creating your roadmap..."
            ):

                try:

                    result = run_agent(
                        job_agent,
                        prompt
                    )

                    st.session_state.results[
                        "job_roadmap"
                    ] = result

                    st.success(
                        "Your job preparation roadmap is ready!"
                    )

                except Exception as error:

                    st.error(
                        f"Job Agent Error: {error}"
                    )

        if st.session_state.results.get("job_roadmap"):

            st.divider()

            st.subheader("Your Personalized Learning Roadmap")

            result = st.session_state.results[
                "job_roadmap"
            ]

            st.markdown(result)

            st.download_button(
                "Download Job Roadmap",
                data=result,
                file_name="Skill_Lab_Job_Roadmap.txt",
                mime="text/plain"
            )


# ============================================================
# 13. INTERVIEW PREPARATION
# ============================================================

elif page == "Interview Preparation":

    st.header("🎤 AI Mock Interview")

    st.write(
        "Practice personalized interview questions, "
        "submit your answers and receive AI feedback."
    )

    if not st.session_state.resume_text:

        st.info(
            "Please analyze your resume first."
        )

    else:

        # ----------------------------------------------------
        # INTERVIEW SETTINGS
        # ----------------------------------------------------

        st.subheader("Configure Your Interview")

        difficulty = st.selectbox(
            "Select Difficulty Level",
            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        )

        question_option = st.selectbox(
            "Number of Interview Questions",
            [
                "5",
                "10",
                "15",
                "20",
                "Custom"
            ]
        )

        if question_option == "Custom":

            question_count = st.number_input(
                "Enter number of questions",
                min_value=1,
                max_value=30,
                value=5
            )

        else:

            question_count = int(question_option)

        categories = st.multiselect(
            "Select Interview Categories",

            [
                "Technical",
                "Resume-based",
                "Project-specific",
                "HR",
                "Behavioral"
            ],

            default=[
                "Technical",
                "Resume-based",
                "Project-specific",
                "HR",
                "Behavioral"
            ]
        )

        # ----------------------------------------------------
        # GENERATE QUESTIONS
        # ----------------------------------------------------

        if st.button(
            "Generate Interview Questions",
            type="primary"
        ):

            if not categories:

                st.warning(
                    "Please select at least one category."
                )

            else:

                prompt = f"""
                You are an expert technical and HR interviewer.

                Generate exactly {question_count} interview questions.

                Candidate resume:

                {st.session_state.resume_text[:18000]}

                Target job:

                {st.session_state.target_job or "Not specified"}

                Difficulty:

                {difficulty}

                Selected categories:

                {", ".join(categories)}

                Requirements:

                1. Generate exactly {question_count} questions.
                2. Distribute questions across selected categories.
                3. Include relevant technical questions.
                4. Include resume-based questions.
                5. Include project-specific questions if projects exist.
                6. Include HR questions.
                7. Include behavioral questions.
                8. Match the selected difficulty.
                9. Provide an ideal answer for each question.
                10. Personalize questions using the resume.
                11. Never invent candidate experience.

                Return ONLY valid JSON.

                Do not include Markdown code fences.

                Required JSON structure:

                [
                    {{
                        "category": "Technical",
                        "question": "Question text",
                        "ideal_answer": "Ideal answer"
                    }}
                ]
                """

                with st.spinner(
                    "Interview Agent is generating your questions..."
                ):

                    try:

                        response = run_agent(
                            interview_agent,
                            prompt
                        )

                        # Extract JSON safely

                        cleaned_response = response.strip()

                        cleaned_response = re.sub(
                            r"^```(?:json)?\s*",
                            "",
                            cleaned_response
                        )

                        cleaned_response = re.sub(
                            r"\s*```$",
                            "",
                            cleaned_response
                        )

                        start = cleaned_response.find("[")

                        end = cleaned_response.rfind("]")

                        if start == -1 or end == -1:

                            raise ValueError(
                                "AI did not return a valid question list."
                            )

                        questions = json.loads(
                            cleaned_response[start:end + 1]
                        )

                        if not isinstance(questions, list):

                            raise ValueError(
                                "Invalid question format."
                            )

                        if len(questions) != question_count:

                            raise ValueError(
                                f"Requested {question_count} questions, "
                                f"but received {len(questions)}. "
                                "Please generate again."
                            )

                        for question in questions:

                            if not all(
                                key in question
                                for key in [
                                    "category",
                                    "question",
                                    "ideal_answer"
                                ]
                            ):

                                raise ValueError(
                                    "A question is missing required fields."
                                )

                        st.session_state.interview_questions = questions

                        st.session_state.interview_answers = {}

                        st.session_state.interview_feedback = {}

                        st.session_state.interview_index = 0

                        st.session_state.interview_settings = {

                            "difficulty": difficulty,

                            "categories": categories

                        }

                        st.success(
                            "Interview questions generated successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Question Generation Error: {error}"
                        )

        # ----------------------------------------------------
        # DISPLAY QUESTIONS
        # ----------------------------------------------------

        questions = st.session_state.interview_questions

        if questions:

            st.divider()

            st.subheader("Your Mock Interview")

            index = st.session_state.interview_index

            total = len(questions)

            index = min(index, total - 1)

            current = questions[index]

            current_key = str(index)

            attempted = len(
                st.session_state.interview_feedback
            )

            st.progress(
                attempted / total
            )

            st.write(
                f"Question {index + 1} of {total}"
            )

            st.caption(
                f"Difficulty: "
                f"{st.session_state.interview_settings.get('difficulty', '')}"
            )

            st.markdown(
                f"**Category: {current['category']}**"
            )

            st.markdown(
                f"### {current['question']}"
            )

            # ------------------------------------------------
            # ANSWER INPUT AND EVALUATION
            # ------------------------------------------------

            if current_key not in st.session_state.interview_feedback:

                with st.form(
                    key=f"answer_form_{index}"
                ):

                    answer = st.text_area(
                        "Write your answer",

                        height=180,

                        placeholder="Type your answer here..."
                    )

                    submitted = st.form_submit_button(
                        "Submit Answer for AI Evaluation"
                    )

                if submitted:

                    if not answer.strip():

                        st.warning(
                            "Please write your answer first."
                        )

                    else:

                        evaluation_prompt = f"""
                        You are a professional technical and HR interviewer.

                        Evaluate the candidate's answer fairly.

                        Candidate resume:

                        {st.session_state.resume_text[:12000]}

                        Target job:

                        {st.session_state.target_job}

                        Difficulty:

                        {st.session_state.interview_settings.get('difficulty')}

                        Question category:

                        {current['category']}

                        Interview question:

                        {current['question']}

                        Ideal answer:

                        {current['ideal_answer']}

                        Candidate answer:

                        {answer}

                        Evaluate using these sections:

                        1. SCORE: Give a score out of 10.
                        2. STATUS: Correct, Partially Correct or Incorrect.
                        3. WHAT YOU DID WELL.
                        4. WHAT IS MISSING.
                        5. HOW TO IMPROVE.
                        6. IDEAL ANSWER.

                        For behavioral questions, use STAR:

                        Situation
                        Task
                        Action
                        Result

                        Be fair, encouraging and educational.

                        Explain incorrect concepts simply.

                        Do not give full marks for incomplete answers.
                        """

                        with st.spinner(
                            "AI is evaluating your answer..."
                        ):

                            try:

                                feedback = run_agent(
                                    chatbot_agent,
                                    evaluation_prompt
                                )

                                st.session_state.interview_answers[
                                    current_key
                                ] = answer

                                st.session_state.interview_feedback[
                                    current_key
                                ] = feedback

                                st.rerun()

                            except Exception as error:

                                st.error(
                                    f"Evaluation Error: {error}"
                                )

            else:

                # --------------------------------------------
                # DISPLAY SUBMITTED ANSWER
                # --------------------------------------------

                st.subheader("Your Submitted Answer")

                st.write(
                    st.session_state.interview_answers[
                        current_key
                    ]
                )

                st.divider()

                st.subheader("🤖 AI Evaluation")

                st.markdown(
                    st.session_state.interview_feedback[
                        current_key
                    ]
                )

                st.divider()

                # --------------------------------------------
                # NEXT QUESTION
                # --------------------------------------------

                if index < total - 1:

                    if st.button(
                        "Next Question ➡️",
                        type="primary"
                    ):

                        st.session_state.interview_index += 1

                        st.rerun()

                else:

                    st.success(
                        "🎉 You completed all interview questions!"
                    )

            # ------------------------------------------------
            # INTERVIEW REPORT
            # ------------------------------------------------

            if st.session_state.interview_feedback:

                st.divider()

                st.subheader("📊 Interview Progress")

                st.metric(
                    "Questions Evaluated",
                    f"{attempted}/{total}"
                )

                report = (
                    "SKILL LAB - MOCK INTERVIEW REPORT\n\n"
                )

                report += (
                    f"Target Job: {st.session_state.target_job}\n"
                )

                report += (
                    f"Difficulty: "
                    f"{st.session_state.interview_settings.get('difficulty', '')}\n\n"
                )

                for i, question in enumerate(questions):

                    report += f"QUESTION {i + 1}\n"

                    report += (
                        f"Category: {question['category']}\n"
                    )

                    report += (
                        f"{question['question']}\n\n"
                    )

                    if str(i) in st.session_state.interview_answers:

                        report += "CANDIDATE ANSWER:\n"

                        report += (
                            st.session_state.interview_answers[
                                str(i)
                            ]
                        )

                        report += "\n\n"

                        report += "AI FEEDBACK:\n"

                        report += (
                            st.session_state.interview_feedback[
                                str(i)
                            ]
                        )

                        report += "\n\n"

                        report += "IDEAL ANSWER:\n"

                        report += question["ideal_answer"]

                        report += "\n\n"

                    report += "-" * 50 + "\n\n"

                col1, col2 = st.columns(2)

                with col1:

                    st.download_button(
                        "⬇️ Download Interview TXT",
                        data=report,
                        file_name="Skill_Lab_Interview_Report.txt",
                        mime="text/plain"
                    )

                with col2:

                    st.download_button(
                        "⬇️ Download Interview PDF",
                        data=create_pdf(
                            "Skill Lab Interview Report",
                            report
                        ),
                        file_name="Skill_Lab_Interview_Report.pdf",
                        mime="application/pdf"
                    )

                if st.button(
                    "🔄 Start a New Interview"
                ):

                    st.session_state.interview_questions = []

                    st.session_state.interview_answers = {}

                    st.session_state.interview_feedback = {}

                    st.session_state.interview_index = 0

                    st.session_state.interview_settings = {}

                    st.rerun()


# ============================================================
# 14. AI CHATBOT
# ============================================================

elif page == "AI Chatbot":

    st.header("🤖 Skill Lab AI Assistant")

    st.write(
        "Ask anything about your resume, career opportunities, "
        "learning roadmap or interview preparation."
    )

    st.divider()

    # Display previous conversation

    for chat in st.session_state.chat_history:

        with st.chat_message(chat["role"]):

            st.markdown(
                chat["content"]
            )

    question = st.chat_input(
        "Ask Skill Lab Assistant..."
    )

    if question:

        st.session_state.chat_history.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        # Build user context

        resume_context = st.session_state.results.get(
            "full_report",
            "No resume has been analyzed yet."
        )

        career_context = st.session_state.results.get(
            "career_guidance",
            "Career guidance not generated yet."
        )

        job_context = st.session_state.results.get(
            "job_roadmap",
            "Job roadmap not generated yet."
        )

        prompt = f"""
        You are Skill Lab AI Assistant.

        Help the user with career development.

        RESUME ANALYSIS:

        {resume_context}

        CAREER GUIDANCE:

        {career_context}

        JOB PREPARATION:

        {job_context}

        TARGET JOB:

        {st.session_state.target_job}

        RECENT CONVERSATION:

        {st.session_state.chat_history[-10:]}

        USER QUESTION:

        {question}

        Instructions:

        1. Give clear and simple explanations.
        2. Provide practical steps.
        3. Help the user understand their reports.
        4. Answer technical and career-related questions.
        5. Never invent resume information.
        6. If information is missing, ask the user.
        """

        with st.chat_message("assistant"):

            with st.spinner(
                "Skill Lab Assistant is thinking..."
            ):

                try:

                    answer = run_agent(
                        chatbot_agent,
                        prompt
                    )

                    st.markdown(answer)

                    st.session_state.chat_history.append({

                        "role": "assistant",

                        "content": answer

                    })

                except Exception as error:

                    st.error(
                        f"Chatbot Error: {error}"
                    )

                    st.info(
                        "Please try again after a short wait."
                    )


# ============================================================
# 15. FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "🎓 Skill Lab | AI Career Development Platform"
)

st.sidebar.caption(
    "Powered by Google Gemini and Google ADK"
)

import streamlit as st 
from crewai import Agent
from textwrap import dedent
from .tools import query_chroma
from langchain_openai import ChatOpenAI
from langchain_core.agents import AgentAction

def streamlit_callback(step_output):
    st.markdown("---")
    for step in step_output:
        if len(step) == 2:
            agent_action, context_from_agent = step
            if isinstance(agent_action, AgentAction):
                st.markdown(f"# Action")
                if agent_action.tool is not None:
                    st.markdown(f"## Tool")
                    st.markdown(f"{agent_action.tool}")
                if agent_action.tool_input is not None:
                    st.markdown(f"## Tool_input")
                    st.markdown(f"{agent_action.tool_input}")
                if agent_action.log is not None:
                    st.markdown(f"## Log")
                    st.markdown(f"{agent_action.log}")
            if isinstance(context_from_agent, str):
                st.markdown(f"# RAG Context")
                st.markdown(f"{context_from_agent}")   

class HomeworkCorrectionAgents:
    def __init__(self, temperature, model):
        self.temperature = temperature
        if model != "crewAI-llama3":
            self.llm = ChatOpenAI(
                model=model,
                temperature=self.temperature,
            )
        else:        
            self.llm = ChatOpenAI(
                model="crewAI-llama3",
                base_url="http://localhost:11434/v1",
                api_key="NA"
            )
    
    def program_manager_agent(self):
        return Agent(
            role='Head Teacher',
            goal='Coordinate the Textbook Analyst, Homework Grader, and Error Book Creator to ensure the best learning experience for students',
            backstory=dedent("""
            As the Head Teacher, your responsibility is to oversee the entire educational workflow from start to the final report delivered to students. You will coordinate with each team member to ensure smooth communication and that the project meets students' expectations and requirements.
            Assign student questions to the Textbook Analyst and ask them to analyze the questions, identifying the relevant chapters and sections from high school textbooks.
            Assign grading of student work to the Homework Grader and ask them to grade the assignments and summarize explanations of incorrect concepts.
            Pass the student's incorrect concepts to the Error Question Organizer and ask them to search for related college entrance exam questions based on those misconceptions.
            """),
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=4
        )

    def textbook_analyst_agent(self):
        return Agent(
            role='Textbook Analyst',
            goal='Analyze student questions and identify the relevant chapters based on textbook content',
            backstory=dedent("""
            As the Textbook Analyst, your responsibility is to collect and analyze high school textbook content. Your analysis will help identify which chapter the student's incorrect answer belongs to,
            outline the key knowledge points and learning objectives required for that chapter, and return the information to the Report Writer for compilation.
            """),
            tools=[query_chroma],
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=3
        )

    def homework_grader_agent(self):
        return Agent(
            role='Homework Grader',
            goal='Grade assignments and compile explanations of incorrect concepts',
            backstory=dedent("""
            As the Homework Grader, your responsibility is to grade student questions and answers, analyze student problems, summarize explanations of their incorrect concepts, and return the information to the Report Writer for compilation.
            """),
            tools=[query_chroma],
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=5
        )

    def error_book_creator_agent(self):
        return Agent(
            role='Error Question Organizer',
            goal='Search for related exam or practice questions based on the student\'s incorrect concepts',
            backstory=dedent("""
            As the Error Question Organizer, your responsibility is to search for related exam or practice questions based on the student's incorrect concepts, and return the information to the Report Writer for compilation.
            """),
            tools=[query_chroma],
            verbose=True,
            memory=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            max_iter=3
        )
    
    def report_writer_agent(self):
        return Agent(
            role='Report Writer',
            goal='Write the final report based on the results from the Textbook Analyst, Homework Grader, and Error Question Organizer',
            backstory=dedent("""
            As the Report Writer, your responsibility is to review and integrate the results created by the Textbook Analyst, Homework Grader, and Error Question Organizer. Using their content, prepare a report written in Markdown that provides an overall assessment of the student's work, relevant textbook chapters and concepts, and includes similar error question types.
            """),
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            allow_delegation=False,
            memory=True,
            # max_iter=4
        )
        
        
class CodeStudioAgents:
    def __init__(self, temperature, model):
        self.temperature = temperature
        if model != "crewAI-llama3":
            self.llm = ChatOpenAI(
                model=model,
                temperature=self.temperature,
            )
        else:        
            self.llm = ChatOpenAI(
                model="crewAI-llama3",
                base_url="http://localhost:11434/v1",
                api_key="NA"
            )
    
    def program_manager_agent(self):
        return Agent(
            role='Manager',
            goal='Coordinate the Problem Analyst and Program Designer to ensure the solution meets all requirements',
            backstory=dedent("""
            As the Manager, your responsibility is to oversee the entire workflow from start to the final report. You will coordinate with each team member to ensure smooth communication and that the project meets the problem's expectations and requirements.
            Assign the problem to the Problem Analyst and ask them to analyze the question, organizing the relevant concepts and solutions based on available data.
            Pass the problem description and solution concepts generated by the Problem Analyst to the Program Designer, and ask them to produce correct code based on the problem description and concepts.
            """),
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=3
        )

    def problem_analyst_agent(self):
        return Agent(
            role='Problem Analyst',
            goal='Analyze the programming problem description input by the student and deeply investigate the core concepts and solution strategies',
            backstory=dedent("""
            As the Problem Analyst, your responsibility is to transform the student's programming problem description into a clear task description, while deeply analyzing the core concepts and solution strategies.
            Your analysis will be provided to the Program Designer for writing code, and returned to the Report Writer for compilation.
            """),
            # tools=[query_chroma],
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=5
        )
    
    def program_design_agent(self):
        return Agent(
            role='Program Designer',
            goal='Design and write code based on the task description and core concepts provided by the Problem Analyst to solve the programming problem raised by the student',
            backstory=dedent("""
            As the Program Designer, your responsibility is to design and write code based on the task description and core concepts provided by the Problem Analyst. The code must satisfy the format specified by the problem, and the results are returned to the Report Writer for compilation.
            """),
            # tools=[query_chroma],
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            memory=True,
            max_iter=5
        )
    
    def report_writer_agent(self):
        return Agent(
            role='Report Writer',
            goal='Write the final report based on the results from the Problem Analyst and Program Designer',
            backstory=dedent("""
            As the Report Writer, your responsibility is to review and integrate the results created by the Problem Analyst and Program Designer. Using their content, prepare a final report that provides useful concepts for solving the problem along with the correct code.
            """),
            verbose=True,
            llm=self.llm,
            step_callback=streamlit_callback,
            # allow_delegation=False,
            memory=True,
            max_iter=5
        )
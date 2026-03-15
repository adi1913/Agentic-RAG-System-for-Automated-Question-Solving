from .tools import query_chroma
from crewai import Task
from textwrap import dedent

class HomeworkCorrectionTasks():
    def project_initiation_task(self, agent, student_answer, student_question):
        return Task(
            description=dedent(f"""
            Initiate the team project by planning the work of other agents and fulfilling student requirements. Develop a project plan that includes analysis requirements and task assignments.
            Student's question: {student_question}
            Student's answer: {student_answer}
            """),
            expected_output=dedent("""
            A detailed project plan with task assignments for each team member, specifying that they should provide content that is helpful to the student.
            """),
            agent=agent,
            # async_execution=True,
        )

    def textbook_analysis_task(self, agent, student_answer, student_question):
        return Task(
            description=dedent(f"""
            Analyze the textbook content and identify the chapters related to the student's incorrect answer.
            Student's question: {student_question}
            Student's answer: {student_answer}
            """),
            expected_output=dedent("""
            A detailed report containing the textbook analysis results, identifying the chapters related to the student's incorrect answer, the necessary knowledge points and learning objectives, and returning the information to the Report Writer for compilation.
            """),
            agent=agent,
            tools=[query_chroma],
            # async_execution=True,
        )

    def homework_grading_task(self, agent, student_answer, student_question):
        return Task(
            description=dedent(f"""
            Grade the student's assignment and compile explanations of their incorrect concepts, or suggest why they may have made the errors.
            Student's question: {student_question}
            Student's answer: {student_answer}
            """),
            expected_output=dedent("""
            A summary of the grading results, focusing on the student's incorrect concepts and explaining what kind of exam traps they fell into. The full solution steps should be presented completely.
            """),
            agent=agent,
            tools=[query_chroma],
            # async_execution=True,
        )

    def error_book_creation_task(self, agent, student_answer, student_question):
        return Task(
            description=dedent(f"""
            Based on the student's incorrect concepts, search for related exam questions or practice problems, compile them, and return them to the Report Writer for compilation.
            Student's question: {student_question}
            Student's answer: {student_answer}
            """),
            expected_output=dedent("""
            A collection of similar question types compiled based on the student's incorrect concepts, or questions from the same chapter, including other exam questions and practice problems. All questions and answer choices must be presented in full.
            """),
            agent=agent,
            tools=[query_chroma],
            # async_execution=True,
        )

    def final_report_task(self, agent, student_answer, student_question):
        return Task(
            description=dedent(f"""
            Review and integrate the results created by the Textbook Analyst, Homework Grader, and Error Question Organizer. Using their content, prepare a final report that provides an overall assessment of the student's work, relevant textbook chapters and concepts, and includes similar error question types.
            Student's question: {student_question}
            Student's answer: {student_answer}
            """),
            expected_output=dedent("""
            A comprehensive final report written in Markdown, after reviewing the textbook analysis, homework grading results, error question collection, and overall suggestions for the student's work. The report should be concise while retaining important information.
            """),
            agent=agent,
            # async_execution=True,
        )
        
        
        
class CodeStudioTasks():
    def project_initiation_task(self, agent, leetcode_question):
        return Task(
            description=dedent(f"""
            Initiate the team project by planning the work of other agents and fulfilling requirements. Develop a project plan that includes analysis requirements and task assignments for solving this LeetCode problem.
            LeetCode problem: {leetcode_question}
            """),
            expected_output=dedent("""
            A detailed project plan with task assignments for each team member, specifying that they should provide responses helpful for solving the problem.
            """),
            agent=agent,
            # async_execution=True,
        )

    def problem_analysis_task(self, agent, leetcode_question):
        return Task(
            description=dedent(f"""
            Analyze the data to make the problem description easier for the Program Designer to understand, and identify the key concepts necessary to solve the problem.
            LeetCode problem: {leetcode_question}
            """),
            expected_output=dedent("""
            A detailed report containing the data analysis results, a revised problem description, the key knowledge points necessary to solve the problem, returned to the Program Designer and to the Report Writer for compilation.
            """),
            agent=agent,
            # tools=[query_chroma],
            # async_execution=True,
        )

    def program_design_task(self, agent, leetcode_question):
        return Task(
            description=dedent(f"""
            Based on the analyst's findings, write Python code to solve the problem, return it to the Report Writer for compilation, and ensure the code runs correctly and answers the problem accurately.
            LeetCode problem: {leetcode_question}
            """),
            expected_output=dedent("""
            Python code that satisfies the problem requirements, returned to the Report Writer for compilation.
            """),
            agent=agent,
            # tools=[query_chroma],
            # async_execution=True,
        )

    def final_report_task(self, agent, leetcode_question):
        return Task(
            description=dedent(f"""
            Review and integrate the results created by the Problem Analyst and Program Designer. Using their content, prepare a final report that provides the core concepts helpful for solving the problem and a reference solution.
            LeetCode problem: {leetcode_question}
            """),
            expected_output=dedent("""
            A comprehensive final report, after reviewing the problem analysis and the Program Designer's code, providing fully commented code, complete code, solution steps, and thought process in the final output.
            """),
            agent=agent,
            # async_execution=True,
        )
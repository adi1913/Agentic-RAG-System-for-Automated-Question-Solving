import os
import shutil
from langchain_community.vectorstores import Chroma
from langchain.schema.document import Document
from embedding import get_embedding
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

class QueryChromaInput(BaseModel):
    query_text: str = Field(description="The query text.")
    database_directory: str = Field(description="The database directory. Specify 'chroma_answer' for Homework Grader, 'chroma_question' for Error Question Organizer, 'chroma_textbook' for Textbook Analyst.")
    number_of_most_similar_results: int = Field(default=3, description="Number of similar results to return.")

class QueryChromaTool(BaseTool):
    name: str = "Query documents similar to the given text"
    description: str = "Query the chroma vector database for similar documents."
    args_schema: type[BaseModel] = QueryChromaInput

    def _run(self, query_text: str, database_directory: str, number_of_most_similar_results: int = 3) -> str:
        database_directory = "chroma/" + database_directory
        vector_database = Chroma(
            persist_directory=database_directory,
            embedding_function=get_embedding(),
        )
        results = vector_database.similarity_search_with_score(
            query_text,
            k=number_of_most_similar_results
        )
        context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
        sources = [doc.metadata.get("id", None) for doc, _score in results]
        context_text = f"### Sources: {sources}\n\n{context_text}"
        return context_text

query_chroma = QueryChromaTool()
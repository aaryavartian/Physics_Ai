import os
from typing import List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.app.services.vector_store import vector_store_service
from backend.app.services.llm_service import llm_service
from backend.app.services.ingestion_service import ingestion_service
from backend.app.models.schemas import QueryResponse, SourceDocument
from loguru import logger

class RAGService:
    def ingest_file(self, file_path: str) -> List[str]:
        """Load, split, and ingest a file into the vector store using IngestionService."""
        logger.info(f"RAG Service starting ingestion for: {file_path}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".pdf":
            chunks = ingestion_service.process_pdf(file_path)
        elif ext in [".txt", ".md"]:
            chunks = ingestion_service.process_text_file(file_path)
        else:
            raise ValueError(f"Unsupported file format for ingestion: {ext}")
            
        # Add chunks to vector database
        ids = vector_store_service.add_documents(chunks)
        return ids

    def answer_query(self, query: str, model_name: Optional[str] = None, subject: Optional[str] = None) -> QueryResponse:
        """Query the vector store for context, build prompt, and call LLM to generate answer."""
        logger.info(f"Received query: '{query}' [Subject Filter: {subject}]")
        
        # 1. Retrieve context chunks
        retrieved_docs = []
        try:
            # Build filter dict if subject is specified and not "All Subjects" or "General"
            search_filter = None
            if subject and subject.strip() and subject.lower() not in ["all subjects", "general"]:
                search_filter = {"subject": subject.strip().replace("_", " ").title()}
            
            retrieved_docs = vector_store_service.similarity_search(query, k=4, filter=search_filter)
        except Exception as e:
            logger.error(f"Failed to query vector store with filter: {e}. Proceeding with general knowledge fallback.")

        # 2. Build prompt context
        context_str = ""
        sources: List[SourceDocument] = []
        
        if retrieved_docs:
            context_elements = []
            for i, doc in enumerate(retrieved_docs):
                source_name = doc.metadata.get("source", "Unknown Document")
                page_num = doc.metadata.get("page", 1)
                content = doc.page_content
                
                # Append to context block
                context_elements.append(
                    f"[Document: {source_name} | Page: {page_num}]\n{content}\n"
                )
                
                # Deduplicate sources displayed in response metadata
                sources.append(
                    SourceDocument(
                        source=source_name,
                        page=page_num,
                        content=content
                    )
                )
            context_str = "\n---\n".join(context_elements)
        else:
            context_str = "No relevant document contexts were found in the database."

        # 3. Create RAG chat prompt template
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", 
             "You are a helpful and expert AI assistant specializing in Engineering Physics.\n"
             "You are provided with context from the user's uploaded engineering physics materials below.\n\n"
             "Guidelines:\n"
             "- Use the provided context to answer the user's question as accurately and mathematically as possible.\n"
             "- If the answer cannot be found in the context, search your internal general knowledge of Engineering Physics, "
             "but explicitly state at the beginning of your response: 'I couldn't find the answer directly in the uploaded documents, "
             "so here is an answer based on general engineering physics principles:'\n"
             "- For all math and physics formulas, equations, or constants, use LaTeX syntax (e.g. $E=mc^2$ or inline $\\Psi$ or block $$\\hat{{H}}\\Psi = E\\Psi$$).\n"
             "- Cite specific documents and pages when referencing details from the context.\n\n"
             "Context:\n{context}"),
            ("human", "{question}")
        ])

        # 4. Generate answer from Gemini LLM
        try:
            llm = llm_service.get_llm(model_name)
            chain = prompt_template | llm | StrOutputParser()
            answer = chain.invoke({
                "context": context_str,
                "question": query
            })
        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            answer = f"Error processing request: I encountered an error communicating with the AI model. Details: {str(e)}"

        return QueryResponse(
            answer=answer,
            sources=sources
        )

rag_service = RAGService()

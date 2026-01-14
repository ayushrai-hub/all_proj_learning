import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_system import RAGSystem
from llm_integration import LLMProcessor, RAGResponse

# Initialize FastAPI app
app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Modify this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system and LLM processor
rag_system = RAGSystem()
llm_processor = LLMProcessor(os.getenv("OPENAI_API_KEY"))
rag_response = RAGResponse(llm_processor)

class Query(BaseModel):
    text: str

class ProcessRequest(BaseModel):
    file_path: str

@app.post("/process")
async def process_document(request: ProcessRequest):
    try:
        # Extract text from PDF
        text = rag_system.process_pdf(request.file_path)
        
        # Create chunks
        chunks = rag_system.process_text(text)
        
        # Create embeddings
        rag_system.create_embeddings(chunks)
        
        # Save processed data
        rag_system.save_to_disk()
        
        return {"message": "Document processed successfully", "num_chunks": len(chunks)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_document(query: Query):
    try:
        # Find relevant chunks
        relevant_chunks = rag_system.find_relevant_chunks(query.text)
        
        # Generate response using LLM
        response = rag_response.get_response(query.text, relevant_chunks)
        
        return response
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    
    # Load existing processed data if available
    if os.path.exists("data/chunks.json"):
        rag_system.load_from_disk()
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
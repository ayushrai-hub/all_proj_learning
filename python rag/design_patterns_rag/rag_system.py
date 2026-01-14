from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import tiktoken
import os
import json

class RAGSystem:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)
        self.chunks = []
        self.embeddings = None
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def process_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks
        """
        tokens = self.tokenizer.encode(text)
        chunks = []
        start = 0
        
        while start < len(tokens):
            # Find end of chunk
            end = start + chunk_size
            chunk_tokens = tokens[start:end]
            
            # Decode chunk tokens back to text
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move start pointer, considering overlap
            start = end - overlap
            
        return chunks

    def process_pdf(self, pdf_path: str) -> str:
        """
        Extract text from PDF
        """
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text()
        return text

    def create_embeddings(self, chunks: List[str]):
        """
        Create embeddings for text chunks
        """
        self.chunks = chunks
        self.embeddings = self.encoder.encode(chunks)
        
    def save_to_disk(self, save_dir: str = "data"):
        """
        Save processed data to disk
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        # Save chunks
        with open(os.path.join(save_dir, "chunks.json"), "w") as f:
            json.dump(self.chunks, f)
            
        # Save embeddings
        np.save(os.path.join(save_dir, "embeddings.npy"), self.embeddings)
        
    def load_from_disk(self, load_dir: str = "data"):
        """
        Load processed data from disk
        """
        # Load chunks
        with open(os.path.join(load_dir, "chunks.json"), "r") as f:
            self.chunks = json.load(f)
            
        # Load embeddings
        self.embeddings = np.load(os.path.join(load_dir, "embeddings.npy"))
        
    def find_relevant_chunks(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Find most relevant chunks for a query using cosine similarity
        """
        query_embedding = self.encoder.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top k chunks
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'chunk': self.chunks[idx],
                'similarity': float(similarities[idx])
            })
            
        return results

# FastAPI app
app = FastAPI()

# Initialize RAG system
rag_system = RAGSystem()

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
        results = rag_system.find_relevant_chunks(query.text)
        
        # Here you would typically pass these chunks along with the query
        # to an LLM for generating the final response
        # For now, we'll just return the most relevant chunks
        
        return {
            "relevant_chunks": results
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Example usage
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
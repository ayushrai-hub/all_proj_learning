from typing import List, Dict
import openai
from tenacity import retry, stop_after_attempt, wait_exponential

class LLMProcessor:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def generate_response(self, query: str, relevant_chunks: List[Dict]) -> str:
        """
        Generate a response using the LLM based on the query and relevant chunks
        """
        # Construct the prompt
        context = "\n\n".join([chunk["chunk"] for chunk in relevant_chunks])
        
        prompt = f"""You are a helpful assistant specialized in design patterns. 
        Use the following context to answer the question. If you cannot answer
        the question based on the context, say so.

        Context:
        {context}

        Question: {query}

        Answer:"""

        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant specialized in design patterns."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        return response.choices[0].message.content

class RAGResponse:
    def __init__(self, llm_processor: LLMProcessor):
        self.llm_processor = llm_processor
        
    def get_response(self, query: str, relevant_chunks: List[Dict]) -> Dict:
        """
        Generate a complete response including both the answer and relevant sources
        """
        try:
            answer = self.llm_processor.generate_response(query, relevant_chunks)
            
            return {
                "answer": answer,
                "sources": [
                    {
                        "text": chunk["chunk"],
                        "similarity": chunk["similarity"]
                    }
                    for chunk in relevant_chunks
                ]
            }
            
        except Exception as e:
            return {
                "error": str(e),
                "answer": "Sorry, I encountered an error while generating the response."
            }

# Example usage
if __name__ == "__main__":
    # Initialize with your OpenAI API key
    llm_processor = LLMProcessor("your-api-key")
    rag_response = RAGResponse(llm_processor)
    
    # Example query and chunks
    query = "What is the Factory Method pattern?"
    chunks = [
        {"chunk": "Factory Method defines an interface for creating objects...", "similarity": 0.95},
        {"chunk": "This pattern is particularly useful when...", "similarity": 0.85}
    ]
    
    # Get response
    response = rag_response.get_response(query, chunks)
    print(response)
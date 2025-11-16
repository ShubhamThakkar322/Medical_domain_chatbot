import os
import json
import sqlite3
import re 
from typing import List, Dict, Any, Optional
from functools import lru_cache
from pydantic import BaseModel, Field

import chromadb
from chromadb.utils import embedding_functions
import requests

# --- Configuration ---
VECTOR_DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_knowledge"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# Assumed Ollama endpoint for the open-source LLM
OLLAMA_API_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3" # Example Llama 3 model
DB_FILE = "chat_history.db"

# --- 1. Pydantic Model for Digital Twin Structured Output ---
class PatientStatusUpdate(BaseModel):
    """Structured data output for patient status or key medical advice."""
    topic_of_query: str = Field(description="The primary medical topic identified (e.g., 'Diabetes', 'Hypertension').")
    risk_level: str = Field(description="Assessment of risk based on query context (e.g., 'Low', 'Moderate', 'Urgent Review').")
    key_recommendation: str = Field(description="A single, actionable medical recommendation.")
    supporting_knowledge_id: List[str] = Field(description="List of IDs or sources from the knowledge base that support the advice.")

# --- Helper for LLM JSON Normalization (THE FIX) ---
def _normalize_json_keys(data: Dict) -> Dict:
    """Recursively converts dictionary keys to snake_case for Pydantic validation."""
    if not isinstance(data, dict):
        return data
    
    normalized_data = {}
    for key, value in data.items():
        # Convert key to snake_case (e.g., "Topic Of Query" -> "topic_of_query")
        normalized_key = key.lower().replace(' ', '_')
        
        # Recursively apply normalization to nested dictionaries/lists
        if isinstance(value, dict):
            normalized_data[normalized_key] = _normalize_json_keys(value)
        elif isinstance(value, list):
            normalized_data[normalized_key] = [_normalize_json_keys(item) for item in value]
        else:
            normalized_data[normalized_key] = value
            
    return normalized_data

# --- 2. Database (SQLite) for Chat History ---
def setup_database():
    """Initializes the SQLite database and the chat_history table."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            session_id TEXT,
            turn INTEGER,
            role TEXT,
            content TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def save_chat_turn(session_id: str, role: str, content: str, turn: int):
    """Saves a single message turn to the chat history database."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (session_id, turn, role, content) VALUES (?, ?, ?, ?)",
        (session_id, turn, role, content)
    )
    conn.commit()
    conn.close()

def get_chat_history(session_id: str) -> List[Dict[str, str]]:
    """Retrieves the history for a given session."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, content FROM chat_history WHERE session_id = ? ORDER BY turn ASC",
        (session_id,)
    )
    history = [{"role": row[0], "content": row[1]} for row in cursor.fetchall()]
    conn.close()
    return history

# --- 3. RAG Core Service ---
class MedicalChatbot:
    """
    Handles RAG, LLM communication, CoT prompting, and Digital Twin output generation.
    """
    def __init__(self):
        """Initializes ChromaDB connection and Embedding Function."""
        try:
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)
            self.client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
            self.collection = self.client.get_collection(name=COLLECTION_NAME, embedding_function=self.ef)
            print("Chatbot initialized and connected to ChromaDB.")
        except Exception as e:
            print(f"Error initializing ChromaDB. Ensure ingestion_pipeline.py has run. Error: {e}")
            self.collection = None

    def _retrieve_context(self, query: str, k: int = 3) -> str:
        """Retrieves relevant medical context from the Vector DB."""
        if not self.collection:
            return "Knowledge base not available."

        results = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=['documents', 'metadatas']
        )
        
        context = ""
        sources = []
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            context += f"--- Source {meta.get('chunk_id', 'N/A')} ---\n{doc}\n\n"
            sources.append(f"Chunk ID: {meta.get('chunk_id')}")

        return context, sources

    @lru_cache(maxsize=128) # --- Caching Implementation ---
    def _call_llm(self, prompt: str, is_structured: bool = False) -> str:
        """
        Communicates with the Ollama LLM endpoint.
        """
        payload = {
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_ctx": 4096
            }
        }
        
        if is_structured:
            payload["format"] = "json"

        try:
            response = requests.post(OLLAMA_API_URL, json=payload, timeout=300)
            response.raise_for_status()
            
            return response.json().get("response", "").strip()
        except requests.exceptions.ConnectionError:
            return f"Error: Could not connect to Ollama at {OLLAMA_API_URL}. Please ensure the server is running and the '{LLM_MODEL}' model is pulled."
        except requests.exceptions.RequestException as e:
            return f"Error during LLM API call: {e}"

    def get_grounded_response(self, session_id: str, query: str) -> Dict[str, Any]:
        """
        Main RAG Chain of Thought (CoT) function.
        """
        # 1. Retrieve Context
        context, sources = self._retrieve_context(query)
        history = get_chat_history(session_id)
        
        # 2. Construct CoT Prompt (Chain of Thought Implementation)
        cot_system_prompt = f"""
        You are a highly analytical and helpful medical assistant. Your task is to provide a concise, factual, and grounded medical response to the user's query.

        You MUST structure your output exactly as follows:
        <REASONING>
        [Internal steps: 1. Identify intent, 2. Analyze context, 3. Synthesize. Only write this reasoning for internal use.]
        </REASONING>
        <FINAL_RESPONSE>
        [Provide the concise, user-facing medical advice here. This must be the only text outside the REASONING block.]
        </FINAL_RESPONSE>

        CONTEXT:
        ---
        {context}
        ---

        CHAT HISTORY:
        {json.dumps(history)}

        User Query: {query}
        """

        # 3. Call LLM for Full Response
        llm_full_response = self._call_llm(cot_system_prompt)
        
        # --- Robust Response Extraction ---
        final_answer_match = re.search(r'<FINAL_RESPONSE>(.*?)</FINAL_RESPONSE>', llm_full_response, re.DOTALL)
        
        if final_answer_match:
            llm_response = final_answer_match.group(1).strip()
        else:
            llm_response = re.sub(r'<REASONING>.*?</REASONING>', '', llm_full_response, flags=re.DOTALL).strip()
            if not llm_response:
                llm_response = llm_full_response
            print(f"Warning: Failed to extract FINAL_RESPONSE tag. Using cleaned or full response.")


        # 4. Generate Digital Twin Structured Output (Still needed internally, even if not shown in frontend)
        twin_prompt = f"Based on the user query '{query}' and the structured output schema, generate the structured JSON object. Focus on summarizing the key takeaway."
        
        structured_json_str = self._call_llm(
            prompt=f"{twin_prompt}\n\nSchema: {PatientStatusUpdate.model_json_schema()}",
            is_structured=True
        )

        try:
            # Step A: Robust JSON parsing to handle LLMs wrapping the desired object
            parsed_dict = json.loads(structured_json_str)
            if len(parsed_dict) == 1 and isinstance(list(parsed_dict.values())[0], dict):
                data_to_validate = list(parsed_dict.values())[0]
            else:
                data_to_validate = parsed_dict
            
            # Step B: Normalize keys before Pydantic validation (THE FIX)
            normalized_data = _normalize_json_keys(data_to_validate)

            # Step C: Validate the normalized output
            twin_data = PatientStatusUpdate.model_validate(normalized_data)
            
        except Exception as e:
            # Fallback handling for total parsing failure
            print(f"Failed to parse structured LLM output (using fallback): {e}. Raw: {structured_json_str}")
            twin_data = PatientStatusUpdate(
                topic_of_query="Unknown", 
                risk_level="Low", 
                key_recommendation="Ensure follow-up with a doctor.",
                supporting_knowledge_id=sources
            )

        # 5. Save and Return
        turn = len(history) // 2 + 1
        save_chat_turn(session_id, "user", query, turn)
        save_chat_turn(session_id, "assistant", llm_response, turn + 1)

        return {
            "response": llm_response,
            "sources": sources,
            "digital_twin_status": twin_data.model_dump()
        }

# --- 4. Voice Integration Mock Functions ---
def transcribe_speech_to_text(audio_data: Any) -> str:
    """Mocks the STT process."""
    print("--- Voice Input Detected ---")
    return "What are the common medications for high blood pressure and what is the target sodium intake?"

def synthesize_text_to_speech(text: str) -> bytes:
    """Mocks the TTS process."""
    print("--- Synthesizing Voice Output ---")
    return b"MOCKED_AUDIO_WAV_DATA"


if __name__ == "__main__":
    setup_database()
    chatbot = MedicalChatbot()
    
    # --- Demo Session ---
    SESSION_ID = "user_123"
    
    print("\n" + "="*50)
    print(f"DEMO STARTING for Session: {SESSION_ID}")
    print("="*50 + "\n")

    # 1. Simulate a Voice Interaction (STT -> RAG -> TTS)
    voice_query = transcribe_speech_to_text(b"some_audio_bytes") 
    print(f"\n[User Query (via STT)]: {voice_query}")
    
    print("\n[Processing RAG and Digital Twin Update...]")
    response_data = chatbot.get_grounded_response(SESSION_ID, voice_query)

    print("\n[Chatbot Response (Text)]:")
    print(response_data['response'])
    
    synthesize_text_to_speech(response_data['response']) # -> TTS

    print("\n[Digital Twin Structured Output (JSON)]:")
    print(json.dumps(response_data['digital_twin_status'], indent=2))
    
    print("\n[Knowledge Sources Used]:")
    print(response_data['sources'])
    
    # 2. Check Caching (Second identical query should be very fast if _call_llm is cached)
    print("\n" + "="*50)
    print("Testing Caching: Repeating the query...")
    print("="*50 + "\n")
    
    response_data_cached = chatbot.get_grounded_response(SESSION_ID, voice_query)
    
    print(f"Chat History Turns: {len(get_chat_history(SESSION_ID)) // 2} (Should be 2)")
    print("\n" + "="*50)
    print("DEMO COMPLETE")
    print("="*50 + "\n")
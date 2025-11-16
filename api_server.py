import uvicorn
import uuid
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware # <-- NEW IMPORT

# Import the core logic from the service file
from chatbot_service import MedicalChatbot, setup_database, transcribe_speech_to_text, synthesize_text_to_speech, PatientStatusUpdate, get_chat_history

# --- Setup ---
setup_database()
chatbot_instance = MedicalChatbot()
app = FastAPI(title="Medical RAG Chatbot API", description="API for grounded medical advice and Digital Twin status updates.")

# --- CORS Middleware Configuration ---
# Allows any frontend (including your index.html opened locally) to communicate with this API
origins = [
    "*", # Allow all origins for the MVP development environment
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Allow all methods (POST, GET, OPTIONS, etc.)
    allow_headers=["*"], # Allow all headers
)
# --- END CORS CONFIG ---


# --- API Request Models ---
class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique ID for the user's session.")
    user_query: str = Field(..., description="The user's text query.")

class VoiceRequest(BaseModel):
    session_id: str = Field(..., description="Unique ID for the user's session.")
    # In a real app, this would be base64-encoded audio data
    audio_data: str = Field(..., description="Base64 encoded audio input string.")

# --- API Endpoints ---

@app.post("/chat", response_model=Dict[str, Any])
async def chat_text_query(request: ChatRequest):
    """Handles standard text chat queries and returns the RAG response and structured Digital Twin data."""
    try:
        response_data = chatbot_instance.get_grounded_response(
            session_id=request.session_id,
            query=request.user_query
        )
        return response_data
    except Exception as e:
        # Log the error properly in a production environment
        raise HTTPException(status_code=500, detail=f"Internal service error: {e}")

@app.post("/voice", response_model=Dict[str, Any])
async def chat_voice_query(request: VoiceRequest):
    """
    Handles voice input:
    1. STT (Mocked) -> Text Query
    2. RAG Processing
    3. TTS (Mocked) -> Audio Response (returns base64 audio string)
    """
    # 1. Speech-to-Text (STT) - Mocked
    # In a real app, this would decode the base64 audio and run it through a model like Whisper
    text_query = transcribe_speech_to_text(request.audio_data)

    # 2. RAG Processing
    response_data = chatbot_instance.get_grounded_response(
        session_id=request.session_id,
        query=text_query
    )
    
    # 3. Text-to-Speech (TTS) - Mocked
    # In a real app, this would synthesize the response into base64 audio
    audio_bytes = synthesize_text_to_speech(response_data['response'])
    
    # Returning the response and the mock audio data (base64 representation)
    return {
        "text_response": response_data['response'],
        "sources": response_data['sources'],
        "digital_twin_status": response_data['digital_twin_status'],
        "audio_response_data": audio_bytes.decode('utf-8') # Mocked to return string
    }

@app.get("/history/{session_id}", response_model=List[dict])
async def get_history(session_id: str):
    """Retrieves the full chat history for a given session ID."""
    return get_chat_history(session_id)


if __name__ == "__main__":
    # To run this server, you would use: uvicorn api_server:app --reload
    print("\n--- To run the API server, execute in terminal: uvicorn api_server:app --reload ---")
    print("--- API available at http://127.0.0.1:8000/docs (Swagger UI) ---")
    # uvicorn.run(app, host="127.0.0.1", port=8000) # Uncomment this line to run directly
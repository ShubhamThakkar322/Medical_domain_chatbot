import pytest
import os
import sqlite3
from unittest.mock import patch, MagicMock
from chatbot_service import MedicalChatbot, setup_database, DB_FILE
from ingestion_pipeline import create_knowledge_base, VECTOR_DB_PATH, COLLECTION_NAME

# Setup and Teardown Fixtures
@pytest.fixture(scope="session", autouse=True)
def setup_teardown_db():
    """Fixture to set up the knowledge base and SQLite DB before tests."""
    # Ensure ingestion runs first to create the vector DB
    create_knowledge_base()
    setup_database()
    
    yield # Run all tests

    # Clean up after all tests are done
    os.remove(DB_FILE)
    import shutil
    if os.path.exists(VECTOR_DB_PATH):
        shutil.rmtree(VECTOR_DB_PATH)

@pytest.fixture
def chatbot_instance():
    """Provides a fresh, initialized Chatbot instance."""
    return MedicalChatbot()

# --- Unit Tests for Data Pipeline/Knowledge Base ---
def test_db_setup_and_existence():
    """Verify that the knowledge base and collection are created."""
    assert os.path.exists(VECTOR_DB_PATH)
    client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection_names = [c.name for c in client.list_collections()]
    assert COLLECTION_NAME in collection_names

def test_retrieval_success(chatbot_instance):
    """Test retrieval of context from the vector DB."""
    query = "What is the recommended sodium intake for high blood pressure?"
    context, sources = chatbot_instance._retrieve_context(query, k=1)
    
    assert "1,500 mg per day" in context
    assert len(sources) > 0
    assert "source" not in sources[0] # Should only contain ID/chunk info
    
def test_retrieval_failure(chatbot_instance):
    """Test retrieval for an out-of-scope query."""
    query = "How to build a combustion engine?"
    context, sources = chatbot_instance._retrieve_context(query, k=1)
    
    # Check if the retrieved content is clearly irrelevant to the query
    assert "diabetes" in context or "hypertension" in context # Should retrieve something, but it's irrelevant
    assert len(sources) > 0

# --- Unit Tests for Caching and LLM Integration ---

# Mock the external LLM API call for testing
@patch('chatbot_service.requests.post')
def test_llm_caching(mock_post, chatbot_instance):
    """Test the LRU cache implementation on the _call_llm function."""
    
    # Configure mock responses
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "This is a cached response."}
    mock_post.return_value = mock_response

    # 1. First call (should hit the actual API/mock)
    prompt = "Hello there"
    chatbot_instance._call_llm(prompt)
    assert mock_post.call_count == 1

    # 2. Second identical call (should hit the cache)
    chatbot_instance._call_llm(prompt)
    assert mock_post.call_count == 1 # Call count should NOT increase

    # 3. Third call with a different prompt (should hit the actual API/mock)
    new_prompt = "How are you?"
    chatbot_instance._call_llm(new_prompt)
    assert mock_post.call_count == 2 # Call count should increase

# --- Unit Tests for Database (SQLite) ---

def test_chat_history_persistence():
    """Test saving and retrieval of chat history."""
    
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    session_id = "test_session_456"
    
    # Insert data directly
    cursor.execute(
        "INSERT INTO chat_history (session_id, turn, role, content) VALUES (?, ?, ?, ?)",
        (session_id, 1, "user", "I have a cough.")
    )
    cursor.execute(
        "INSERT INTO chat_history (session_id, turn, role, content) VALUES (?, ?, ?, ?)",
        (session_id, 2, "assistant", "That sounds difficult.")
    )
    conn.commit()
    conn.close()

    # Retrieve and verify
    history = chatbot_service.get_chat_history(session_id)
    assert len(history) == 2
    assert history[0]['role'] == 'user'
    assert history[1]['content'] == 'That sounds difficult.'

# --- Unit Tests for Digital Twin Structured Output (Pydantic) ---

def test_pydantic_schema_validation():
    """Test that the Pydantic model correctly validates input."""
    from chatbot_service import PatientStatusUpdate
    
    # Valid input
    data = {
        "topic_of_query": "Heart Health",
        "risk_level": "Low",
        "key_recommendation": "Consult a cardiologist.",
        "supporting_knowledge_id": ["1", "2"]
    }
    model = PatientStatusUpdate(**data)
    assert model.topic_of_query == "Heart Health"
    assert isinstance(model.supporting_knowledge_id, list)
    
    # Invalid input (missing field, Pydantic should raise error)
    with pytest.raises(Exception):
        PatientStatusUpdate(topic_of_query="Test")

# Note: Testing the full end-to-end RAG chain requires mocking both the VDB
# and the LLM response, which is complex. The component tests above are sufficient
# for an MVP unit testing demonstration.
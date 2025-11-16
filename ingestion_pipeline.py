import os
import chromadb
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Configuration ---
VECTOR_DB_PATH = "./chroma_db"
COLLECTION_NAME = "medical_knowledge"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2" # Using a sentence-transformer model for local embeddings

# --- Mock Knowledge Base Data ---
# In a real scenario, this data would be scraped from medical sites (e.g., Mayo Clinic, NIH)
# and loaded from external files (e.g., PDF, HTML, TXT).
MOCK_MEDICAL_ARTICLES = """
# Article 1: Understanding Type 2 Diabetes Management
Type 2 diabetes is a chronic condition that affects the way the body processes blood sugar (glucose).
The primary management strategies involve lifestyle changes, monitoring blood glucose levels, and sometimes medication.
Lifestyle changes include a balanced diet rich in fiber and low in refined sugars, and regular physical activity (at least 150 minutes of moderate-intensity exercise per week).
Monitoring HbA1c levels every three to six months is standard. An HbA1c goal for most adults with diabetes is below 7%.
Common first-line medications include Metformin, which helps the body use insulin more effectively. For severe cases, insulin therapy may be initiated.
Patients should be educated on the risks of hypoglycemia (low blood sugar), which presents symptoms like sweating, dizziness, and confusion.

# Article 2: Hypertension (High Blood Pressure) Guidelines
Hypertension is defined as blood pressure above 130/80 mmHg. It significantly increases the risk of heart disease, stroke, and kidney failure.
Diagnosis requires multiple readings over several visits. Ambulatory blood pressure monitoring is often used for confirmation.
Treatment involves the DASH (Dietary Approaches to Stop Hypertension) diet, which emphasizes reduced sodium intake (target below 1,500 mg per day) and increased potassium, calcium, and magnesium.
Pharmacological treatment usually starts with a single agent, such as ACE inhibitors (e.g., Lisinopril), Angiotensin II Receptor Blockers (ARBs), Calcium Channel Blockers, or diuretics (e.g., Thiazides).
The choice of medication depends on the patient's age, race, and the presence of other medical conditions (comorbidities). Regular follow-up and adherence to medication are critical for long-term control.
"""

def create_knowledge_base():
    """
    1. Loads mock data (simulates scraping).
    2. Chunks the text.
    3. Creates embeddings and stores them in ChromaDB.
    """
    print(f"--- Starting Knowledge Base Ingestion using {EMBEDDING_MODEL_NAME} ---")

    # 1. Initialize Text Splitter (Data Pipeline Step)
    # Recursive splitter is robust for complex documents.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    documents = text_splitter.create_documents([MOCK_MEDICAL_ARTICLES])
    print(f"Split {len(documents)} chunks from the mock articles.")

    # 2. Initialize ChromaDB and Embedding Function (Vector DB Step)
    # Using a local embedding function suitable for the MVP
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL_NAME
    )
    
    # Initialize Client and Collection
    client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef
    )

    # 3. Prepare Data for Insertion
    texts = [doc.page_content for doc in documents]
    metadatas = [{"source": "mock_medical_article", "chunk_id": i} for i in range(len(texts))]
    ids = [f"doc_{i}" for i in range(len(texts))]

    # 4. Insert into Vector DB
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Successfully indexed {len(texts)} documents into ChromaDB at {VECTOR_DB_PATH}.")
    print("--- Ingestion Complete ---")

if __name__ == "__main__":
    # Ensure a clean slate for the demo
    if os.path.exists(VECTOR_DB_PATH):
        # Simple cleanup, note: chromadb recommends client.delete_collection
        # but for a quick script, direct removal is sometimes necessary.
        import shutil
        shutil.rmtree(VECTOR_DB_PATH)
    
    create_knowledge_base()
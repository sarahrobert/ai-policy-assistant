from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import numpy as np

# ═══════════════════════════════
# SETUP
# ═══════════════════════════════

embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# ═══════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════

def load_and_embed_pdf(file_path: str) -> tuple:
    """
    Load a PDF, split into chunks, convert to vectors.
    Returns (texts, vectorstore, chunk_count)
    """
    # Load PDF pages
    loader = PyPDFLoader(file_path)
    pages  = loader.load()

    # Split into chunks
    chunks = splitter.split_documents(pages)
    texts  = [chunk.page_content for chunk in chunks]

    # Convert to vectors
    vectors     = embeddings_model.embed_documents(texts)
    vectorstore = list(zip(texts, vectors))

    return texts, vectorstore, len(chunks)


def cosine_similarity(a, b) -> float:
    """
    Measure similarity between two vectors.
    Returns score between 0.0 (different) and 1.0 (identical meaning)
    """
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search_single_store(vectorstore, query: str, k: int = 3) -> list:
    """
    Search one vectorstore for relevant chunks.
    Returns top k most relevant texts.
    """
    query_vector = embeddings_model.embed_query(query)
    scored = [
        (cosine_similarity(query_vector, vec), text)
        for text, vec in vectorstore
    ]
    scored.sort(reverse=True)
    return [text for score, text in scored[:k]]


def search_multiple_stores(vectorstores: list, query: str, k: int = 3) -> str:
    """
    Search MULTIPLE vectorstores at once.
    Combines results from all documents and returns top k overall.
    This is the multi-document RAG feature.
    """
    all_scored = []

    # Search each vectorstore
    for vectorstore in vectorstores:
        query_vector = embeddings_model.embed_query(query)
        scored = [
            (cosine_similarity(query_vector, vec), text)
            for text, vec in vectorstore
        ]
        all_scored.extend(scored)   # combine all results

    # Sort all results together — best from ANY document comes first
    all_scored.sort(reverse=True)

    # Take top k overall
    top_chunks = [text for score, text in all_scored[:k]]
    return "\n\n".join(top_chunks)
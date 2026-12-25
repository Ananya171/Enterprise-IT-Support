
# ==========================================================
# PINECONE VECTOR DATABASE CONFIGURATION
# ==========================================================

import time

from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import get_settings


# Load configuration from .env through config.py
settings = get_settings()


# Embedding model: text-embedding-3-small
# It generates vectors containing 1536 dimensions.
EMBEDDING_DIMENSION = 1536


# Global variables to reuse initialized objects.
# Initially None because objects are created only when needed.
_embeddings = None
_vectorstore = None


# ==========================================================
# 1. CREATE OPENAI EMBEDDING MODEL
# ==========================================================

def get_embeddings():
    global _embeddings

    # Create the embedding model only once.
    # Reuse the same object on subsequent function calls.
    if _embeddings is None:

        # Check whether OpenAI API key is configured.
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")

        _embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key
        )

    return _embeddings


# ==========================================================
# 2. CREATE OR CONNECT TO PINECONE INDEX
# ==========================================================

def ensure_index():

    # Check whether Pinecone API key is configured.
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    # Establish connection with Pinecone.
    pc = Pinecone(api_key=settings.pinecone_api_key)

    # Get the index name from configuration.
    index_name = settings.pinecone_index_name

    # Fetch all existing index names.
    existing_indexes = [
        index["name"] for index in pc.list_indexes()
    ]

    # Check whether our required index already exists.
    if index_name not in existing_indexes:

        # Create a new index if it doesn't exist.
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        # Wait until Pinecone finishes creating the index.
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    else:

        # If the index already exists, verify its dimension.
        # Never automatically delete an existing index because
        # it may contain important document embeddings.
        index_info = pc.describe_index(index_name)

        if index_info.dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Dimension mismatch! "
                f"Existing index: {index_info.dimension}, "
                f"Expected: {EMBEDDING_DIMENSION}"
            )

    # Return the connected Pinecone index.
    return pc.Index(index_name)


# ==========================================================
# 3. CREATE LANGCHAIN VECTOR STORE
# ==========================================================

def get_vectorstore():

    global _vectorstore

    # Initialize vector store only once.
    if _vectorstore is None:

        # Connect to the Pinecone index.
        index = ensure_index()

        # Connect Pinecone with LangChain.
        _vectorstore = PineconeVectorStore(
            index=index,

            # Model used to convert text into vectors.
            embedding=get_embeddings(),

            # Namespace acts like a logical partition
            # inside the Pinecone index.
            namespace=settings.pinecone_namespace
        )

    return _vectorstore


# ==========================================================
# 4. CREATE RETRIEVER
# ==========================================================

def get_retriever():

    # Convert vector store into a retriever.
    # k=4 means retrieve the 4 most relevant chunks.
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k}
    )


# ==========================================================
# 5. ADD DOCUMENT CHUNKS TO PINECONE
# ==========================================================

def add_documents(chunks):

    # Get the initialized vector store.
    store = get_vectorstore()

    # Convert chunks into embeddings and store them in Pinecone.
    # LangChain handles embedding generation and insertion.
    return store.add_documents(chunks)

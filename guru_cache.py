"""Streamlit-cached helpers shared by the chat page and the admin page.

Caches here are shared by every user of the app; only the admin page clears the
library caches, after it changes the library.
"""

import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer

import guru_library

EMBEDDING_MODEL_NAME = guru_library.EMBEDDING_MODEL_NAME

# For data that every page run needs. Streamlit's hosting runs the whole script every
# 5 minutes as a health check; shorter caching would keep the Neon database awake all day
# and use up its free compute hours. The app clears these caches when it changes the data.
QUIET_TTL = 6 * 3600


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load the embedding model once per server, shared by all users."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_data(show_spinner=False, max_entries=20, ttl=6 * 3600)
def embed_chunks(chunks):
    """Embed a tuple of chunk texts. Vectors are normalised so inner product = cosine similarity."""
    model = load_embedding_model()
    embeddings = model.encode(
        list(chunks), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    return embeddings.astype("float32")


def build_faiss_index(embeddings):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


@st.cache_data(show_spinner=False, ttl=QUIET_TTL, max_entries=10)
def library_games(url):
    """Every game in the library, for the searchable picker."""
    return guru_library.list_library_games(url, limit=5000)


@st.cache_data(show_spinner=False, ttl=300, max_entries=200)
def library_documents(url, bgg_id):
    return guru_library.get_game_documents(url, bgg_id)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=50)
def library_chunks(url, document_ids):
    """Chunks and embeddings of a set of documents (a sorted tuple of ids)."""
    return guru_library.load_chunks(url, document_ids)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=200)
def search_bgg_games(url, query):
    return guru_library.search_bgg_games(url, query)


def clear_library_caches():
    library_games.clear()
    library_documents.clear()
    library_chunks.clear()

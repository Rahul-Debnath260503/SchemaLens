from schemalens.config import SchemaLensSettings
from schemalens.vectorstores.base import VectorStore
from schemalens.vectorstores.faiss_store import FaissVectorStore
from schemalens.vectorstores.postgres_store import PostgresVectorStore


def create_vector_store(settings: SchemaLensSettings) -> VectorStore:
    if settings.use_faiss:
        return FaissVectorStore(settings)
    return PostgresVectorStore(settings)


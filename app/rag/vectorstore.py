
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings


settings = get_settings()

_embeddings = None
_vectorstore = None


EMBEDDING_DIMENSIONS = {
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
    "all-mpnet-base-v2": 768,
    "sentence-transformers/all-mpnet-base-v2": 768,
    "baai/bge-small-en-v1.5": 384,
    "baai/bge-base-en-v1.5": 768,
    "baai/bge-large-en-v1.5": 1024,
}


def get_embedding_dimension(
    model_name: str | None = None
) -> int:

    name = (
        model_name or settings.embedding_model or ""
    ).strip()

    if not name:
        raise RuntimeError(
            "Embedding model is not configured"
        )

    normalized = name.lower()

    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]

    raise ValueError(
        f"Unsupported embedding model '{name}' for Pinecone. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )


def get_embeddings():

    global _embeddings

    if _embeddings is None:

        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32
            },
        )

    return _embeddings


def ensure_index():

    if not settings.pinecone_api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is missing"
        )

    desired_dimension = get_embedding_dimension()

    pc = Pinecone(
        api_key=settings.pinecone_api_key
    )

    index_name = settings.pinecone_index_name

    existing_indexes = [
        x["name"] for x in pc.list_indexes()
    ]

    # Create a new index if it does not exist
    if index_name not in existing_indexes:

        print(
            f"Creating Pinecone index: {index_name} "
            f"with dimension {desired_dimension}"
        )

        pc.create_index(
            name=index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )

    # Wait until the index is ready
    timeout_seconds = 120
    start_time = time.monotonic()

    while True:

        index_info = pc.describe_index(index_name)

        if index_info.status["ready"]:
            break

        if time.monotonic() - start_time > timeout_seconds:
            raise TimeoutError(
                f"Pinecone index '{index_name}' "
                "did not become ready within 120 seconds."
            )

        time.sleep(2)

    # Validate embedding dimensions
    current_dimension = getattr(
        index_info, "dimension", None
    )

    if current_dimension is None and isinstance(
        index_info, dict
    ):
        current_dimension = index_info.get("dimension")

    if current_dimension != desired_dimension:

        raise RuntimeError(
            f"Pinecone index dimension mismatch. "
            f"Existing dimension: {current_dimension}. "
            f"Required dimension: {desired_dimension}. "
            "Configure a new Pinecone index name "
            "and re-ingest your documents."
        )

    print(
        f"Pinecone index ready: {index_name} "
        f"(dimension={desired_dimension})"
    )

    return pc.Index(index_name)


def get_vectorstore():

    global _vectorstore

    if _vectorstore is None:

        embeddings = get_embeddings()

        index = ensure_index()

        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=embeddings,
            namespace=settings.pinecone_namespace,
        )

    return _vectorstore


def get_retriever():

    return get_vectorstore().as_retriever(
        search_kwargs={
            "k": settings.top_k
        }
    )


def add_documents(chunks):

    if not chunks:
        return []

    store = get_vectorstore()

    return store.add_documents(chunks)

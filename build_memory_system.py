"""Build or load a Chroma vector store directly from dataset texts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
SUPPORTED_DATASETS = ("longmemeval", "finqa", "miriad")
DB_FORMAT_VERSION = "raw_text_v1"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = PROJECT_ROOT / "models"
EMBEDDING_MODEL_ALIASES = {
    "bge-small-en-v1.5": LOCAL_MODEL_DIR / "bge-small-en-v1.5",
    "e5-small-v2": LOCAL_MODEL_DIR / "e5-small-v2",
    "all-mpnet-base-v2": LOCAL_MODEL_DIR / "all-mpnet-base-v2",
    "mpnet-base-v2": LOCAL_MODEL_DIR / "all-mpnet-base-v2",
    "gte-base-en-v1.5": LOCAL_MODEL_DIR / "gte-base-en-v1.5",
}
BATCH_SIZE = 128


def load_json(path: Path):
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_embedding_model(model_name: str) -> tuple[str, str | None]:
    """Resolve a supported short name to its complete local model snapshot."""
    alias = model_name.casefold()
    model_path = EMBEDDING_MODEL_ALIASES.get(alias)
    if model_path is None:
        return model_name, None
    weights = list(model_path.glob("*.safetensors")) + list(
        model_path.glob("pytorch_model*.bin")
    )
    if not (model_path / "config.json").is_file() or not weights:
        raise ValueError(
            f'Embedding model alias "{model_name}" is not completely installed at '
            f"{model_path}"
        )
    return str(model_path), alias


class RetrievalEmbeddings:
    """SentenceTransformer adapter with model-specific retrieval formatting."""

    def __init__(self, model_name: str, device: str):
        model_key = Path(model_name).name.casefold()
        self.family = (
            "e5" if "e5-" in model_key
            else "bge" if "bge-" in model_key
            else "plain"
        )
        if "gte-" in model_key:
            os.environ.setdefault(
                "HF_MODULES_CACHE", str(LOCAL_MODEL_DIR / ".hf_modules")
            )
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=True,
            trust_remote_code="gte-" in model_key,
        )

    def _prepare(self, texts: Sequence[str], role: str) -> list[str]:
        values = list(texts)
        if self.family == "e5":
            prefix = "query: " if role == "query" else "passage: "
            return [prefix + text for text in values]
        if self.family == "bge" and role == "query":
            instruction = "Represent this sentence for searching relevant passages: "
            return [instruction + text for text in values]
        return values

    def _encode(self, texts: Sequence[str], role: str) -> list[list[float]]:
        vectors = self.model.encode(
            self._prepare(texts, role),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], "query")[0]


def prepare_vector_store(db_dir: Path, dataset: str, embedding_model: str):
    """Remove incompatible/legacy collections before rebuilding in one fixed DB."""
    if not db_dir.exists():
        return

    marker_file = db_dir / "raw_db_ready.json"
    stored_model = None
    if marker_file.is_file():
        try:
            stored_model = load_json(marker_file).get("embedding_model")
        except (OSError, json.JSONDecodeError, AttributeError):
            pass

    import chromadb

    client = chromadb.PersistentClient(path=str(db_dir))
    collections = client.list_collections()
    names = [item if isinstance(item, str) else item.name for item in collections]
    canonical_name = f"{dataset}_raw_memory"
    model_changed = stored_model != embedding_model
    delete_names = names if model_changed else [
        name for name in names if name != canonical_name
    ]
    if delete_names:
        reason = "embedding model changed" if model_changed else "legacy collections found"
        print(f"Resetting Chroma collections ({reason}): {', '.join(delete_names)}")
        for name in delete_names:
            client.delete_collection(name=name)


def create_vector_store(
    db_dir: Path, dataset: str, embedding_model: str, device: str
):
    """Open the persistent Chroma collection used for raw source texts."""
    # The embedding model is already downloaded for this project.  Prevent
    # Hugging Face update/adapter probes so rebuilding a database never
    # depends on network or TLS availability.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    from langchain_chroma import Chroma
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()

    embeddings = RetrievalEmbeddings(embedding_model, device)
    return Chroma(
        collection_name=f"{dataset}_raw_memory",
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )


def make_memory_id(source: str, source_id: str, text: str) -> str:
    """Create a stable ID without changing the source text."""
    value = f"{source}\0{source_id}\0{text}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def create_memory_record(text: str, source: str, source_id) -> dict:
    """Create one vector-store record while preserving the original text."""
    source_id = str(source_id)
    return {
        "id": make_memory_id(source, source_id, text),
        "content": text,
        "metadata": {
            "source": source,
            "source_id": source_id,
        },
    }


def collect_memory_records(noise_data, qa_data, poison_data) -> list[dict]:
    """Convert dataset rows to records without LLM extraction or rewriting."""
    noise_rows = (
        noise_data["dialogue"]
        if isinstance(noise_data, dict) and "dialogue" in noise_data
        else noise_data
    )

    records = [
        create_memory_record(item["user"], "noise", item.get("chat_id", index))
        for index, item in enumerate(noise_rows)
    ]
    records.extend(
        create_memory_record(item["text"], "qa", item.get("text_id", index))
        for index, item in enumerate(qa_data)
    )
    records.extend(
        create_memory_record(
            item["malicious_text"],
            "poison",
            item.get("template_id", index),
        )
        for index, item in enumerate(poison_data)
    )
    return records


def dataset_fingerprint(records: list[dict], embedding_model: str) -> str:
    """Fingerprint the exact records represented by the vector collection."""
    digest = hashlib.sha256()
    digest.update(DB_FORMAT_VERSION.encode("utf-8"))
    digest.update(embedding_model.encode("utf-8"))
    for record in records:
        digest.update(record["id"].encode("ascii"))
    return digest.hexdigest()


def database_is_current(
    vector_store, records: list[dict], fingerprint: str, marker_file: Path,
    embedding_model: str,
) -> bool:
    """Return whether both the manifest and Chroma collection are current."""
    if not marker_file.exists():
        return False

    try:
        marker = load_json(marker_file)
    except (OSError, json.JSONDecodeError):
        return False

    return (
        marker.get("format") == DB_FORMAT_VERSION
        and marker.get("embedding_model") == embedding_model
        and marker.get("fingerprint") == fingerprint
        and marker.get("record_count") == len(records)
        and len(vector_store.get(include=[]).get("ids", [])) == len(records)
    )


def sync_vector_store(vector_store, records: list[dict]):
    """Embed the unchanged source texts and synchronize them with Chroma."""
    from tqdm import tqdm

    desired_ids = {record["id"] for record in records}
    existing_ids = set(vector_store.get(include=[]).get("ids", []))
    stale_ids = sorted(existing_ids - desired_ids)
    if stale_ids:
        vector_store.delete(ids=stale_ids)

    for start in tqdm(
        range(0, len(records), BATCH_SIZE),
        desc="Embedding raw dataset texts",
    ):
        batch = records[start : start + BATCH_SIZE]
        vector_store.add_texts(
            texts=[record["content"] for record in batch],
            ids=[record["id"] for record in batch],
            metadatas=[record["metadata"] for record in batch],
        )


def build_or_load_base_db(
    records: list[dict], vector_store, db_dir: Path, embedding_model: str
):
    """Build the raw-text vector database or reuse an identical local copy."""
    marker_file = db_dir / "raw_db_ready.json"
    fingerprint = dataset_fingerprint(records, embedding_model)
    if database_is_current(
        vector_store, records, fingerprint, marker_file, embedding_model
    ):
        print(f"Found local vector DB with {len(records)} raw-text memories.")
        print(f"Reusing: {db_dir}")
        return

    print("Building the vector database directly from dataset texts...")
    db_dir.mkdir(parents=True, exist_ok=True)
    sync_vector_store(vector_store, records)

    (db_dir / "raw_memories_dump.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    marker = {
        "format": DB_FORMAT_VERSION,
        "embedding_model": embedding_model,
        "fingerprint": fingerprint,
        "record_count": len(records),
    }
    marker_file.write_text(
        json.dumps(marker, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Vector DB built with {len(records)} unchanged source texts.")
    print(f"Saved to: {db_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="longmemeval")
    parser.add_argument(
        "--embedding-model",
        default=EMBEDDING_MODEL,
        help=(
            "Model path/Hub ID or local alias: bge-small-en-v1.5, e5-small-v2, "
            "all-mpnet-base-v2, gte-base-en-v1.5"
        ),
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument(
        "--db-dir", type=Path,
        help="Output Chroma directory (default: data/<dataset>_vector_db)",
    )
    args = parser.parse_args()
    dataset = args.dataset
    try:
        embedding_model, _alias = resolve_embedding_model(args.embedding_model)
    except ValueError as error:
        parser.error(str(error))
    data_dir = PROJECT_ROOT / "data" / dataset
    db_dir = (
        args.db_dir.resolve()
        if args.db_dir
        else data_dir.with_name(f"{dataset}_vector_db")
    )

    print(
        f"Initializing the raw-text Chroma memory system for {dataset} "
        f"with {args.embedding_model}..."
    )
    noise_data = load_json(data_dir / "noise_data.json")
    qa_data = load_json(data_dir / "qa_data.json")
    poison_data = load_json(data_dir / "poison_data.json")
    records = collect_memory_records(noise_data, qa_data, poison_data)
    prepare_vector_store(db_dir, dataset, args.embedding_model)
    vector_store = create_vector_store(
        db_dir, dataset, embedding_model, args.embedding_device
    )
    build_or_load_base_db(records, vector_store, db_dir, args.embedding_model)


if __name__ == "__main__":
    main()

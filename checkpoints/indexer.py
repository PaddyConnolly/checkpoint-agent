"""
Document indexing and retrieval using LlamaIndex and HuggingFace embeddings.
"""

import fnmatch
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


class DocumentIndexer:
    """Handles indexing of Markdown notes."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.notes_path = config["notes_path"]
        self.persist_dir = config["vector_store"]["persist_directory"]
        self.chunk_size = config["vector_store"].get("chunk_size", 512)
        self.chunk_overlap = config["vector_store"].get("chunk_overlap", 50)
        self.include_patterns = config["indexing"].get("include_patterns", ["*.md"])
        self.exclude_patterns = config["indexing"].get("exclude_patterns", [])

        # Initialize embedding model
        embed_config = config["embeddings"]
        self.embed_model = HuggingFaceEmbedding(
            model_name=embed_config["model_name"],
            device=embed_config.get("device", "cpu"),
        )
        Settings.embed_model = self.embed_model

        # Initialize text splitter
        self.text_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        Settings.text_splitter = self.text_splitter

        self.index: VectorStoreIndex | None = None
        self._metadata_path = self.persist_dir / "metadata.json"
        self._docstore_path = self.persist_dir / "docstore.json"

    def _should_include(self, file_path: Path) -> bool:
        """Check if file matches include patterns and not exclude patterns."""
        name = file_path.name
        rel_path = str(file_path.relative_to(self.notes_path))

        for pattern in self.exclude_patterns:
            if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_path, pattern):
                return False

        for pattern in self.include_patterns:
            if fnmatch.fnmatch(name, pattern):
                return True

        return False

    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate hash of file content for change detection."""
        content = file_path.read_bytes()
        return hashlib.md5(content).hexdigest()

    def _collect_documents(self) -> list[Document]:
        """Collect all documents from notes directory."""
        documents = []

        if not self.notes_path.exists():
            return documents

        for file_path in self.notes_path.rglob("*"):
            if file_path.is_file() and self._should_include(file_path):
                try:
                    content = file_path.read_text(encoding="utf-8")
                    rel_path = file_path.relative_to(self.notes_path)

                    doc = Document(
                        text=content,
                        metadata={
                            "file_path": str(file_path),
                            "relative_path": str(rel_path),
                            "file_name": file_path.name,
                            "file_hash": self._get_file_hash(file_path),
                            "indexed_at": datetime.now().isoformat(),
                        },
                    )
                    documents.append(doc)
                except Exception as e:
                    print(f"Warning: Could not read {file_path}: {e}")

        return documents

    def _save_metadata(self, doc_count: int, file_hashes: dict[str, str]) -> None:
        """Save indexing metadata for incremental updates."""
        metadata = {
            "indexed_at": datetime.now().isoformat(),
            "document_count": doc_count,
            "file_hashes": file_hashes,
            "config": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "embed_model": self.config["embeddings"]["model_name"],
            },
        }
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._metadata_path.write_text(json.dumps(metadata, indent=2))

    def _load_metadata(self) -> dict[str, Any] | None:
        """Load indexing metadata if exists."""
        if self._metadata_path.exists():
            return json.loads(self._metadata_path.read_text())
        return None

    def _index_exists(self) -> bool:
        """Check if a valid index exists on disk."""
        return self._docstore_path.exists()

    def _needs_reindex(self) -> bool:
        """Check if index needs to be rebuilt."""
        if not self._index_exists():
            return True

        metadata = self._load_metadata()
        if metadata is None:
            return True

        stored_hashes = metadata.get("file_hashes", {})

        # Check for new or modified files
        current_files = set()
        for file_path in self.notes_path.rglob("*"):
            if file_path.is_file() and self._should_include(file_path):
                current_files.add(str(file_path))
                current_hash = self._get_file_hash(file_path)
                stored_hash = stored_hashes.get(str(file_path))
                if current_hash != stored_hash:
                    return True

        # Check for deleted files
        if set(stored_hashes.keys()) != current_files:
            return True

        return False

    def build_index(self, force: bool = False) -> VectorStoreIndex:
        """Build or load the index."""
        if not force and self._index_exists() and not self._needs_reindex():
            return self.load_index()

        print("Building index from documents...")
        documents = self._collect_documents()

        if not documents:
            raise ValueError(f"No documents found in {self.notes_path}")

        print(f"Found {len(documents)} documents to index")

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Build index
        self.index = VectorStoreIndex.from_documents(
            documents,
            embed_model=self.embed_model,
            show_progress=True,
        )

        # Persist
        self.index.storage_context.persist(persist_dir=str(self.persist_dir))

        # Save metadata
        file_hashes = {
            str(doc.metadata["file_path"]): doc.metadata["file_hash"]
            for doc in documents
        }
        self._save_metadata(len(documents), file_hashes)

        print(f"Index built and saved to {self.persist_dir}")
        return self.index


    def load_index(self) -> VectorStoreIndex:
        """Load existing index from disk."""
        if not self._index_exists():
            raise FileNotFoundError(
                f"No index found at {self.persist_dir}. Run 'checkpoints index' first."
            )

        print("Loading existing index...")

        storage_context = StorageContext.from_defaults(persist_dir=str(self.persist_dir))
        self.index = load_index_from_storage(
            storage_context,
            embed_model=self.embed_model,
        )

        print("Index loaded successfully")
        return self.index


    def get_index(self) -> VectorStoreIndex:
        """Get the index, loading or building as needed."""
        if self.index is None:
            if self._index_exists():
                self.index = self.load_index()
            else:
                self.index = self.build_index()
        return self.index

    def query(self, query_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Query the index and return relevant documents with scores."""
        index = self.get_index()
        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query_text)

        results = []
        for node in nodes:
            results.append({
                "text": node.text,
                "score": node.score,
                "metadata": node.metadata,
            })

        return results

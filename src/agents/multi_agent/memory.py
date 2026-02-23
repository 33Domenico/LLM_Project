"""
Long-term memory management using FAISS and vector search.
"""

import os
import pickle
import torch
import numpy as np

from typing import Dict, List, Any, Optional
from datetime import datetime
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

from src.core.logger import Logger


class MemoryManager:
    """
    Manages long-term memory for UML diagram generation using LangChain's FAISS.
    
    Supports semantic search to find similar past solutions.
    """
    
    def __init__(
        self,
        embedder: SentenceTransformer,
        db_path: str,
        model_name: str,
    ):
        """
        Initialize memory manager with LangChain FAISS.
        
        Args:
            embedder: SentenceTransformer model for semantic search
            db_path: Path to the FAISS index file
            model_name: Name of the HuggingFace model to use for embeddings
        """
        self.embedder = embedder
        self.db_path = db_path
        os.makedirs(self.db_path, exist_ok=True)

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        
        # Create embedding function
        self.embedding_function = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Load or create FAISS vector store
        index_file = os.path.join(db_path, "index.faiss")
        if os.path.exists(index_file):
            try:
                self.vector_store = FAISS.load_local(
                    db_path,
                    self.embedding_function,
                    allow_dangerous_deserialization=True
                )
                Logger.log_info(f"MemoryManager loaded existing FAISS index from {db_path}")
            except Exception as load_error:
                self.vector_store = None
                Logger.log_warning(
                    "Failed to load existing FAISS index. "
                    f"Starting with empty memory. Error: {load_error}"
                )
        else:
            # Create empty vector store
            self.vector_store = None
            Logger.log_info(f"MemoryManager initialized with empty FAISS index")

    @staticmethod
    def _coerce_limit(limit: Any, default: int = 2) -> int:
        """Coerce retrieval limits to a safe positive int (handles numpy scalars)."""
        try:
            coerced = int(limit)
        except Exception:
            coerced = default
        return max(1, coerced)

    @staticmethod
    def _sanitize_value(value: Any) -> Any:
        """Convert non-primitive metadata values (e.g. numpy scalars) to safe Python types."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, dict):
            return {
                str(k): MemoryManager._sanitize_value(v)
                for k, v in value.items()
            }

        if isinstance(value, list):
            return [MemoryManager._sanitize_value(v) for v in value]

        if isinstance(value, tuple):
            return [MemoryManager._sanitize_value(v) for v in value]

        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            try:
                return MemoryManager._sanitize_value(tolist())
            except Exception:
                pass

        item = getattr(value, "item", None)
        if callable(item):
            try:
                return MemoryManager._sanitize_value(item())
            except Exception:
                pass

        return str(value)

    def _normalize_index_to_docstore_id(self) -> None:
        """Normalize FAISS index mapping keys to int to avoid numpy/int key mismatches."""
        if self.vector_store is None:
            return

        mapping = getattr(self.vector_store, "index_to_docstore_id", None)
        if not isinstance(mapping, dict) or not mapping:
            return

        normalized_mapping = {}
        for raw_key, raw_value in mapping.items():
            try:
                key = int(raw_key)
            except Exception:
                key = raw_key
            normalized_mapping[key] = raw_value

        self.vector_store.index_to_docstore_id = normalized_mapping

    def _safe_similarity_search(self, requirements: str, k: int):
        """Run retrieval with fallback for corrupted/mismatched FAISS mapping keys."""
        try:
            self._normalize_index_to_docstore_id()
            return self.vector_store.similarity_search(requirements, k=k)
        except KeyError as key_error:
            Logger.log_warning(
                f"Standard similarity_search failed with mapping KeyError ({key_error}). "
                "Trying safe fallback retrieval."
            )

            query_vector = self.embedding_function.embed_query(requirements)
            query_matrix = np.array([query_vector], dtype=np.float32)

            fetch_k = max(k * 4, k)
            _, indices = self.vector_store.index.search(query_matrix, fetch_k)

            fallback_docs = []
            seen_doc_ids = set()
            for idx in indices[0]:
                if idx == -1:
                    continue

                int_idx = int(idx)
                doc_id = self.vector_store.index_to_docstore_id.get(int_idx)
                if doc_id is None:
                    doc_id = self.vector_store.index_to_docstore_id.get(str(int_idx))

                if doc_id is None or doc_id in seen_doc_ids:
                    continue

                doc = self.vector_store.docstore.search(doc_id)
                if doc is None:
                    continue

                fallback_docs.append(doc)
                seen_doc_ids.add(doc_id)

                if len(fallback_docs) >= k:
                    break

            return fallback_docs

    def save_diagram(
        self,
        requirements: str,
        diagram: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save a validated diagram to FAISS long-term memory.
        
        Args:
            requirements: Original requirements text
            diagram: PlantUML diagram code
            metadata: Optional metadata
            
        Returns:
            ID of the stored record
        """
        timestamp = datetime.now().isoformat()
        
        full_metadata = metadata or {}
        full_metadata.update({
            "diagram": diagram,
            "timestamp": timestamp
        })
        
        doc = Document(
            page_content=requirements,
            metadata=full_metadata
        )
        
        # Create vector store if it doesn't exist
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents([doc], self.embedding_function)
        else:
            self.vector_store.add_documents([doc])
        
        # Save to disk
        self.vector_store.save_local(self.db_path)
        
        Logger.log_info("Diagram saved to FAISS memory")
        return timestamp
    
    def retrieve_similar_diagrams(
        self,
        requirements: str,
        limit: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Retrieve similar diagrams from FAISS memory using vector search.
        
        Args:
            requirements: Requirements text to search for
            limit: Maximum number of results
            
        Returns:
            List of similar diagram records
        """
        try:
            # Check if vector store exists
            if self.vector_store is None:
                Logger.log_info("No memories stored yet, returning empty list")
                return []

            k = self._coerce_limit(limit)
            results = self._safe_similarity_search(requirements, k=k)
            
            diagrams = []
            for doc in results:
                safe_metadata = self._sanitize_value(doc.metadata)
                diagrams.append({
                    "requirements": doc.page_content,
                    "diagram": safe_metadata.get("diagram", ""),
                    "timestamp": safe_metadata.get("timestamp", ""),
                    "metadata": {
                        meta_key: meta_value
                        for meta_key, meta_value in safe_metadata.items()
                        if meta_key not in ["diagram", "timestamp"]
                    }
                })
            
            Logger.log_info(f"Retrieved {len(diagrams)} similar diagrams from FAISS")
            return diagrams
            
        except Exception as e:
            Logger.log_warning(f"Memory retrieval failed: {e}")
            return []
    
    def clear_memory(self) -> None:
        """Clear all memory from the database and reinitialize."""
        try:
            # Remove only FAISS artifacts from db_path (do not remove data folders)
            index_files = ["index.faiss", "index.pkl"]
            for filename in index_files:
                file_path = os.path.join(self.db_path, filename)
                if os.path.exists(file_path) and os.path.isfile(file_path):
                    os.remove(file_path)
            
            # Reset vector store
            self.vector_store = None
            
            Logger.log_info("Memory cleared and reinitialized")
        except Exception as e:
            Logger.log_error(f"Failed to clear memory: {e}")



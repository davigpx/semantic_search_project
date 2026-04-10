from typing import List, Optional, Dict
import chromadb
from chromadb.config import Settings


class VectorStore:
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "documents"
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = collection_name
        self.collection = None

    def create_collection(self, metadata: Optional[Dict] = None):
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata=metadata
        )

    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict]] = None
    ):
        if self.collection is None:
            self.create_collection()
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None
    ) -> Dict:
        if self.collection is None:
            raise ValueError("Collection não criada. Use create_collection() primeiro.")
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )

    def get_collection_info(self) -> Dict:
        if self.collection is None:
            raise ValueError("Collection não criada.")
        return {
            "name": self.collection.name,
            "count": self.collection.count(),
            "metadata": self.collection.metadata
        }

    def delete_collection(self):
        self.client.delete_collection(self.collection_name)
        self.collection = None

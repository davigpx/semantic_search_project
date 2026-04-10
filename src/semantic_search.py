from typing import List, Dict, Any
from src.embeddings import EmbeddingsModel
from src.vector_store import VectorStore


class SemanticSearchSystem:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        persist_directory: str = "./chroma_db",
        collection_name: str = "documents"
    ):
        self.embeddings = EmbeddingsModel(model_name)
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name
        )

    def index_documents(
        self,
        documents: List[str],
        ids: List[str] = None,
        metadatas: List[Dict] = None
    ):
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        embeddings = self.embeddings.embed_documents(documents)
        self.vector_store.create_collection()
        self.vector_store.add_documents(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def search(
        self,
        query: str,
        n_results: int = 5
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embeddings.embed_query(query)
        results = self.vector_store.search(query_embedding, n_results)

        formatted_results = []
        for i in range(len(results["documents"][0])):
            result = {
                "document": results["documents"][0][i],
                "id": results["ids"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {}
            }
            if results.get("distances"):
                result["similarity"] = 1 - results["distances"][0][i]
            formatted_results.append(result)

        return formatted_results

    def get_stats(self) -> Dict[str, Any]:
        try:
            info = self.vector_store.get_collection_info()
            return {
                "collection_name": info["name"],
                "document_count": info["count"],
                "embedding_model": type(self.embeddings).__name__
            }
        except:
            return {"status": "sem dados indexados"}

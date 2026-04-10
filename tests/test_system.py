import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import EmbeddingsModel
from src.vector_store import VectorStore
from src.semantic_search import SemanticSearchSystem


class TestEmbeddings:
    def test_embeddings_dimensions(self):
        emb = EmbeddingsModel("all-MiniLM-L6-v2")
        assert emb.dimension == 384

    def test_embed_documents(self):
        emb = EmbeddingsModel("all-MiniLM-L6-v2")
        texts = ["texto um", "texto dois"]
        result = emb.embed_documents(texts)
        assert len(result) == 2
        assert len(result[0]) == 384

    def test_embed_query(self):
        emb = EmbeddingsModel("all-MiniLM-L6-v2")
        result = emb.embed_query("test query")
        assert len(result) == 384


class TestVectorStore:
    def test_add_and_search(self, tmp_path):
        store = VectorStore(persist_directory=str(tmp_path / "test_db"))
        store.create_collection()
        
        docs = ["doc1", "doc2", "doc3"]
        emb = EmbeddingsModel()
        embeddings = emb.embed_documents(docs)
        
        store.add_documents(
            ids=["1", "2", "3"],
            embeddings=embeddings,
            documents=docs
        )
        
        results = store.search(embeddings[0], n_results=2)
        assert len(results["documents"][0]) == 2


class TestSemanticSearchSystem:
    def test_index_and_search(self, tmp_path):
        system = SemanticSearchSystem(
            persist_directory=str(tmp_path / "chroma_test")
        )

        docs = [
            "Python é uma linguagem de programação.",
            "JavaScript é usado para desenvolvimento web.",
            "Machine learning envolve algoritmos e dados."
        ]

        system.index_documents(docs)
        results = system.search("o que é Python?", n_results=2)

        assert len(results) == 2
        assert results[0]["document"] is not None
        assert "similarity" in results[0]

    def test_search_returns_top_results(self, tmp_path):
        system = SemanticSearchSystem(
            persist_directory=str(tmp_path / "chroma_test2")
        )

        docs = [
            "gato é um animal doméstico",
            "cachorro é o melhor amigo do homem",
            "pássaro voa no céu"
        ]

        system.index_documents(docs)
        results = system.search("animais de estimação", n_results=3)

        assert len(results) == 3
        assert "similarity" in results[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

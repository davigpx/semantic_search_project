from src.semantic_search import SemanticSearchSystem


def main():
    documents = [
        "Python é uma linguagem de programação de alto nível.",
        "Machine learning é um ramo da inteligência artificial.",
        "Redes neurais são modelos computacionais inspirados no cérebro.",
        "Deep learning usa redes neurais com múltiplas camadas.",
        "NLP Processamento de Linguagem Natural estuda textos.",
        "Embeddings transformam texto em vetores numéricos.",
        "Busca semântica encontra documentos por significado.",
        "ChromaDB é um banco de dados de vetores open source.",
        "Similaridade de cosseno mede ângulo entre vetores.",
        "Transformers são arquiteturas de redes neurais para NLP.",
        "Davi é um nome comum em países de língua portuguesa."
    ]

    ids = [f"doc_{i}" for i in range(len(documents))]
    metadatas = [{"index": i, "topic": "ai"} for i in range(len(documents))]

    print("Inicializando sistema de busca semântica...\n")

    system = SemanticSearchSystem()

    print("Indexando documentos...")
    system.index_documents(documents, ids, metadatas)
    print(f"Indexados {len(documents)} documentos.\n")

    queries = [
        "o que é machine learning?",
        "como funcionam redes neurais?",
        "o que são embeddings?",
        "banco de dados de vetores",
        "Processamento de Linguagem Natural",
        "Quem é o Davi?"
    ]

    print("=" * 60)
    print("TESTES DE BUSCA SEMÂNTICA")
    print("=" * 60)

    for query in queries:
        print(f"\nConsulta: '{query}'")
        print("-" * 40)
        
        results = system.search(query, n_results=3)
        
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['document']}")
            print(f"     Similaridade: {r['similarity']:.4f}")

    print("\n" + "=" * 60)
    print("ESTATÍSTICAS")
    print("=" * 60)
    stats = system.get_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

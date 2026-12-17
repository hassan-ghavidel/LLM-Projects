import json
import faiss
import numpy as np

from .config import VECTOR_DB_DIR, TOP_K


class VectorStore:

    def __init__(self, embedding_dimension=384):

        self.embedding_dimension = embedding_dimension

        self.index = faiss.IndexFlatIP(
            embedding_dimension
        )

        self.documents = []

    def add_documents(self, embeddings, documents):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if len(embeddings) != len(documents):
            raise ValueError(
                "Number of embeddings must match number of documents."
            )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension does not match the index."
            )

        if len(documents) == 0:
            return

        self.index.add(embeddings)

        self.documents.extend(documents)

        print("Documents added:", len(documents))

    def search(self, query_embedding, top_k=None):

        if self.index.ntotal == 0:
            return []

        if top_k is None:
            top_k = TOP_K

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Query embedding dimension does not match the index."
            )

        number_to_search = min(
            top_k,
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query_embedding,
            number_to_search
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            document = self.documents[index].copy()

            document["similarity_score"] = float(score)

            results.append(document)

        return results

    def save(self):

        VECTOR_DB_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        index_path = VECTOR_DB_DIR / "faiss.index"

        documents_path = VECTOR_DB_DIR / "documents.json"

        faiss.write_index(
            self.index,
            str(index_path)
        )

        with open(
            documents_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("Vector database saved successfully!")

    @classmethod
    def load(cls):

        index_path = VECTOR_DB_DIR / "faiss.index"

        documents_path = VECTOR_DB_DIR / "documents.json"

        if not index_path.exists() or not documents_path.exists():
            raise FileNotFoundError(
                "Vector database not found. "
                "Please process your PDFs first."
            )

        index = faiss.read_index(str(index_path))

        with open(
            documents_path,
            "r",
            encoding="utf-8"
        ) as file:

            documents = json.load(file)

        vector_store = cls(
            embedding_dimension=index.d
        )

        vector_store.index = index

        vector_store.documents = documents

        print("Vector database loaded successfully!")

        return vector_store

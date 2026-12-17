from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL_NAME


class TextEmbedder:

    def __init__(self):
        """
        Load the sentence embedding model.
        """

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        print("Embedding model loaded!")

    def embed_texts(self, texts):
        """
        Convert a list of text chunks into numerical vectors.
        """

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings

    def embed_query(self, query):
        """
        Convert a single question into a numerical vector.
        """

        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding

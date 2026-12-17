from .config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(documents):
    """
    Divide extracted PDF text into smaller chunks.

    Each chunk preserves:
        - source PDF filename
        - original page number
        - chunk text
    """

    all_chunks = []

    for document in documents:

        text = document["text"]

        # Split text into words
        words = text.split()

        start = 0

        while start < len(words):

            end = start + CHUNK_SIZE

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                all_chunks.append({
                    "source": document["source"],
                    "page": document["page"],
                    "text": chunk_text
                })

            # Move forward while keeping an overlap
            start += CHUNK_SIZE - CHUNK_OVERLAP

    return all_chunks

from .embedder import TextEmbedder
from .vector_store import VectorStore
from .llm import ResearchLLM


class ResearchAssistant:

    def __init__(self):

        print("Initializing Research Assistant...")

        self.embedder = TextEmbedder()

        self.vector_store = VectorStore.load()

        self.llm = ResearchLLM()

        print("Research Assistant is ready!")

    def retrieve(self, question, top_k=4):

        query_embedding = self.embedder.embed_query(
            question
        )

        retrieved_documents = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        return retrieved_documents

    def build_prompt(self, question, retrieved_documents):

        context_parts = []

        for i, document in enumerate(
            retrieved_documents,
            start=1
        ):

            passage = (
                f"[Source {i}]\n"
                f"Paper: {document['source']}\n"
                f"Page: {document['page']}\n"
                f"Text: {document['text']}"
            )

            context_parts.append(passage)

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a scientific research assistant.

Answer the user's question using the scientific
passages provided below.

Instructions:
1. Explain the answer clearly.
2. Do not invent scientific facts.
3. If the passages do not contain enough information,
   explicitly say that the available sources are insufficient.
4. Include citations using the format [Source 1],
   [Source 2], etc.
5. Distinguish information directly supported by the
   papers from your own explanations.

Scientific passages:

{context}

User question:

{question}

Answer:
"""

        return prompt

    def ask(self, question, top_k=4):

        print("Searching scientific papers...")

        retrieved_documents = self.retrieve(
            question,
            top_k=top_k
        )

        if not retrieved_documents:

            return {
                "question": question,
                "answer": "No relevant scientific passages were found.",
                "sources": []
            }

        prompt = self.build_prompt(
            question,
            retrieved_documents
        )

        print("Generating answer...")

        answer = self.llm.generate(
            prompt,
            max_new_tokens=500
        )

        sources = []

        for i, document in enumerate(
            retrieved_documents,
            start=1
        ):

            sources.append({
                "source_id": f"Source {i}",
                "paper": document["source"],
                "page": document["page"],
                "similarity_score": document["similarity_score"],
                "text": document["text"]
            })

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

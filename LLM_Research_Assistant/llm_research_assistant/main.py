import argparse
import json

from .config import PAPERS_DIR, OUTPUTS_DIR
from .pdf_loader import load_all_pdfs
from .chunker import chunk_documents
from .embedder import TextEmbedder
from .vector_store import VectorStore
from .rag import ResearchAssistant


def ingest_papers():

    print("\n========== PDF INGESTION ==========")

    documents = load_all_pdfs()

    if not documents:
        print("No PDF text was extracted.")
        print("Please check your papers folder.")
        return

    print("Total extracted pages:", len(documents))

    print("\n========== CHUNKING ==========")

    chunks = chunk_documents(documents)

    print("Total chunks created:", len(chunks))

    if not chunks:
        print("No text chunks were created.")
        return

    print("\n========== EMBEDDING ==========")

    embedder = TextEmbedder()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedder.embed_texts(texts)

    print("Embedding matrix shape:", embeddings.shape)

    print("\n========== VECTOR DATABASE ==========")

    vector_store = VectorStore(
        embedding_dimension=embeddings.shape[1]
    )

    vector_store.add_documents(embeddings, chunks)

    vector_store.save()

    print("\n========== INGESTION COMPLETE ==========")
    print("PDF pages:", len(documents))
    print("Text chunks:", len(chunks))
    print("Vector dimension:", embeddings.shape[1])


def ask_question(question):

    print("\n========== RESEARCH ASSISTANT ==========")

    assistant = ResearchAssistant()

    result = assistant.ask(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:

        print(
            f"\n[{source['source_id']}] "
            f"{source['paper']} - Page {source['page']}"
        )

        print("Similarity:", round(
            source["similarity_score"], 4
        ))

        print("Retrieved text:")
        print(source["text"])

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUTS_DIR / "last_answer.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print("\nAnswer saved to:", output_file)


def main():

    parser = argparse.ArgumentParser(
        description="LLM Research Assistant"
    )

    parser.add_argument(
        "command",
        choices=["ingest", "ask"]
    )

    parser.add_argument(
        "--question",
        type=str
    )

    args = parser.parse_args()

    if args.command == "ingest":

        ingest_papers()

    elif args.command == "ask":

        if not args.question:
            parser.error("Please provide --question")

        ask_question(args.question)


if __name__ == "__main__":
    main()

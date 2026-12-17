import fitz
from pathlib import Path

from .config import PAPERS_DIR


def load_pdf(pdf_path):
    """
    Extract text from a PDF, page by page.

    Returns a list of dictionaries.
    Each dictionary contains:
        - source: PDF filename
        - page: page number
        - text: extracted text
    """

    pdf_path = Path(pdf_path)

    documents = []

    with fitz.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": text
            })

    return documents


def load_all_pdfs():
    """
    Read every PDF inside the papers folder.
    """

    all_documents = []

    pdf_files = list(PAPERS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in:", PAPERS_DIR)
        return all_documents

    for pdf_path in pdf_files:

        print("Reading:", pdf_path.name)

        documents = load_pdf(pdf_path)

        all_documents.extend(documents)

        print("Extracted pages:", len(documents))

    return all_documents

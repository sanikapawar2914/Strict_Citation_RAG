
import json
import pymupdf

from docling.document_converter import DocumentConverter
from config import DOCUMENTS_DIR, OUTPUTS_DIR


def load_pdf(file_path):

    documents = []

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text(sort=True).strip()

            if not text:
                continue

            documents.append({
                "text": text,
                "source": file_path.name,
                "page": page_number,
                "section": f"Page {page_number}",
                "parser": "pymupdf"
            })

    return documents


def load_with_docling(file_path):

    documents = []

    converter = DocumentConverter()

    print("Processing document using Docling...")

    result = converter.convert(file_path)

    document = result.document

    for page_number in sorted(document.pages):

        text = document.export_to_markdown(
            page_no=page_number
        ).strip()

        if not text:
            continue

        documents.append({
            "text": text,
            "source": file_path.name,
            "page": page_number,
            "section": f"Page {page_number}",
            "parser": "docling"
        })

    return documents


def load_text(file_path):

    text = file_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        return []

    return [{
        "text": text,
        "source": file_path.name,
        "page": None,
        "section": "Full document",
        "parser": "text"
    }]


def load_documents():

    documents = []

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):

        if not file_path.is_file():
            continue

        print(f"\nProcessing: {file_path.name}")

        extension = file_path.suffix.lower()

        if extension == ".pdf":

            if file_path.name == "RBI-HandbookofRegulations.pdf":

                records = load_with_docling(file_path)

            else:

                records = load_pdf(file_path)

        elif extension in [".txt", ".md"]:

            records = load_text(file_path)

        else:

            continue

        documents.extend(records)

        print(f"Extracted records: {len(records)}")

    return documents


def main():

    documents = load_documents()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUTS_DIR / "extracted_documents.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nTotal records: {len(documents)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()

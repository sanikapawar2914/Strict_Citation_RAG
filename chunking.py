
import json
import re

from transformers import AutoTokenizer

from config import (
    OUTPUTS_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def split_table_row(line):
    return [
        cell.strip()
        for cell in line.strip().strip("|").split("|")
    ]


def is_separator(line):
    return (
        "|" in line
        and bool(re.fullmatch(r"[\s|:\-]+", line))
    )


def extract_blocks(text):

    lines = text.splitlines()

    blocks = []
    paragraphs = []
    section = ""

    i = 0

    while i < len(lines):

        line = lines[i].strip()

        # Identify section headings
        if line.startswith("#"):

            if paragraphs:
                blocks.append({
                    "text": "\n".join(paragraphs),
                    "type": "text",
                    "section": section
                })

                paragraphs = []

            section = line.lstrip("#").strip()

            paragraphs.append(line)

            i += 1
            continue

        # Identify Markdown tables
        if (
            line.startswith("|")
            and i + 1 < len(lines)
            and is_separator(lines[i + 1])
        ):

            if paragraphs:
                blocks.append({
                    "text": "\n".join(paragraphs),
                    "type": "text",
                    "section": section
                })

                paragraphs = []

            headers = split_table_row(line)

            i += 2

            while i < len(lines):

                if not lines[i].strip().startswith("|"):
                    break

                cells = split_table_row(lines[i])

                if len(cells) == len(headers):

                    for j in range(1, len(headers)):

                        if cells[j]:

                            prefix = (
                                f"Section: {section}\n"
                                f"Row: {cells[0]}\n"
                                f"Column: {headers[j]}\n"
                                "Value: "
                            )

                            blocks.append({
                                "text": cells[j],
                                "prefix": prefix,
                                "type": "table",
                                "section": section
                            })

                    # Preserve tables with only one column
                    if len(headers) == 1:
                        blocks.append({
                            "text": cells[0],
                            "prefix": headers[0] + ": ",
                            "type": "table",
                            "section": section
                        })

                else:

                    # Preserve rows that cannot be parsed
                    blocks.append({
                        "text": (
                            " | ".join(headers)
                            + "\n" + lines[i]
                        ),
                        "type": "text",
                        "section": section
                    })

                i += 1

        else:

            paragraphs.append(lines[i])

            i += 1

    if paragraphs:

        blocks.append({
            "text": "\n".join(paragraphs),
            "type": "text",
            "section": section
        })

    return blocks


def split_text(text, tokenizer, size):

    if size <= CHUNK_OVERLAP:
        raise ValueError("Insufficient chunk space")

    tokens = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False
    )

    offsets = tokens["offset_mapping"]

    pieces = []

    start = 0

    while start < len(offsets):

        end = min(start + size, len(offsets))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        pieces.append(
            text[start_char:end_char]
        )

        if end == len(offsets):
            break

        start = end - CHUNK_OVERLAP

    return pieces


def create_chunks(documents, tokenizer):

    chunks = []

    for document in documents:

        if document["parser"] == "docling":

            blocks = extract_blocks(document["text"])

        else:

            blocks = [{
                "text": document["text"],
                "type": "text",
                "section": document["section"]
            }]

        for block in blocks:

            prefix = block.get("prefix", "")

            prefix_tokens = len(
                tokenizer.encode(
                    prefix,
                    add_special_tokens=False
                )
            )

            available_size = CHUNK_SIZE - prefix_tokens

            pieces = split_text(
                block["text"],
                tokenizer,
                available_size
            )

            for piece in pieces:

                chunk_text = prefix + piece

                token_count = len(
                    tokenizer.encode(
                        chunk_text,
                        add_special_tokens=False
                    )
                )

                chunks.append({
                    "chunk_id": f"chunk_{len(chunks) + 1}",
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"],
                    "section": (
                        block["section"]
                        or document["section"]
                    ),
                    "parser": document["parser"],
                    "content_type": block["type"],
                    "token_count": token_count
                })

    return chunks


def main():

    input_file = OUTPUTS_DIR / "extracted_documents.json"

    with open(input_file, "r", encoding="utf-8") as file:

        documents = json.load(file)

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    print("Creating structure-aware chunks...")

    chunks = create_chunks(documents, tokenizer)

    output_file = OUTPUTS_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    table_chunks = sum(
        chunk["content_type"] == "table"
        for chunk in chunks
    )

    print(f"Total document records: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Table chunks: {table_chunks}")
    print(f"Text chunks: {len(chunks) - table_chunks}")
    print(f"Chunks saved to: {output_file}")


if __name__ == "__main__":
    main()

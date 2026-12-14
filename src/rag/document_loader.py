from pathlib import Path
from pypdf import PdfReader
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_docx_blocks(document):
    """
    Yield paragraphs and tables in the order they appear,
    so table rows are not silently dropped (python-docx's
    .paragraphs skips tables entirely).
    """

    body = document.element.body

    for child in body.iterchildren():

        if isinstance(child, CT_P):
            yield Paragraph(child, document)

        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def table_to_text(table):
    """
    Serialise a table with explicit " | " separators so
    the chunker can keep header and rows together.
    """

    rows = []

    for row in table.rows:

        cells = [
            cell.text.replace("\n", " ").strip()
            for cell in row.cells
        ]

        # Skip rows that are completely empty

        if any(cells):
            rows.append(" | ".join(cells))

    return "\n".join(rows)


def load_document_with_metadata(file_path):

    file_path = Path(file_path)

    file_extension = file_path.suffix.lower()

    documents = []

    # Handle PDF files
    if file_extension == ".pdf":

        pdf_reader = PdfReader(str(file_path))

        for page_number, page in enumerate(
            pdf_reader.pages,
            start=1
        ):

            page_text = page.extract_text() or ""

            document = {
                "text": page_text,
                "source": file_path.name,
                "page": page_number
            }

            documents.append(document)

    # Handle Word documents
    elif file_extension == ".docx":

        word_document = Document(str(file_path))

        blocks = []

        for block in iter_docx_blocks(word_document):

            if isinstance(block, Table):

                table_text = table_to_text(block)

                if table_text:
                    blocks.append(table_text)

            else:

                paragraph_text = block.text.strip()

                if paragraph_text:
                    blocks.append(paragraph_text)

        document_text = "\n\n".join(blocks)

        document = {
            "text": document_text,
            "source": file_path.name,
            "page": None
        }

        documents.append(document)

    # Handle plain-text files
    elif file_extension == ".txt":

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            document_text = file.read()

        document = {
            "text": document_text,
            "source": file_path.name,
            "page": None
        }

        documents.append(document)

    else:

        raise ValueError(
            f"Unsupported file type: {file_extension}. "
            "Supported types are PDF, DOCX and TXT."
        )

    return documents


# Keep the original function for backward compatibility
def load_document(file_path):

    documents = load_document_with_metadata(file_path)

    text_parts = []

    for document in documents:

        text_parts.append(document["text"])

    combined_text = "\n\n".join(text_parts)

    return combined_text
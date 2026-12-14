
import re


# Lines that belong to a table or a column-aligned block.
# PDF extraction usually separates columns with runs of
# spaces or a table marker; DOCX tables are emitted with
# explicit " | " separators by the loader.

_TABLE_CELL_SPLIT = re.compile(r"\s{2,}|\t|\s*\|\s*")
_LIST_ITEM = re.compile(
    r"^\s*(?:[-*•‣◦]|\d{1,3}[.)])\s+"
)


def split_into_sentences(text):
    """
    Split text into sentences while preserving sentence punctuation.
    Also handle paragraph and line breaks.
    """

    sentences = re.split(
        r'(?<=[.!?])\s+|\n+',
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def split_long_sentence(sentence, chunk_size):
    """
    Split a sentence that exceeds chunk_size into smaller
    word-based pieces.
    """

    words = sentence.split()
    pieces = []
    current = ""

    for word in words:

        if len(word) > chunk_size:
            if current:
                pieces.append(current)
                current = ""

            for i in range(0, len(word), chunk_size):
                pieces.append(word[i:i + chunk_size])

            continue

        candidate = f"{current} {word}".strip()

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                pieces.append(current)

            current = word

    if current:
        pieces.append(current)

    return pieces


def is_table_row(line):
    """
    Heuristic: is this line part of a table / column layout?

    We only treat a line as tabular when it has a real
    structure — pipe separators, tabs, three or more
    whitespace-separated cells, or two cells one of which
    contains a number. Ordinary prose that happens to
    contain a double space is ignored.
    """

    stripped = line.strip()

    if not stripped:
        return False

    if stripped.count("|") >= 2:
        return True

    if "\t" in line:
        return True

    cells = [cell for cell in _TABLE_CELL_SPLIT.split(stripped) if cell]

    if len(cells) >= 3:
        return True

    if (
        len(cells) == 2
        and len(stripped) <= 100
        and any(re.search(r"\d", cell) for cell in cells)
    ):
        return True

    return False


def is_list_item(line):
    return bool(_LIST_ITEM.match(line))


def split_into_blocks(text):
    """
    Group text into (kind, lines) blocks.

    kind is one of "table", "list" or "text". Keeping
    these groups intact is what prevents a table header
    from ending up in a different chunk than its rows.
    """

    blocks = []

    current_kind = None
    current_lines = []

    def flush():
        nonlocal current_kind, current_lines

        if current_lines:
            blocks.append((current_kind, current_lines))

        current_kind = None
        current_lines = []

    for line in text.splitlines():

        if not line.strip():
            flush()
            continue

        if is_table_row(line):
            kind = "table"
        elif is_list_item(line):
            kind = "list"
        else:
            kind = "text"

        if current_kind is not None and kind != current_kind:
            flush()

        current_kind = kind
        current_lines.append(line)

    flush()

    return blocks


def table_pieces(lines, chunk_size):
    """
    Keep a table in one piece when it fits. When it does
    not, split on row boundaries but repeat the header row
    in every piece so columns stay interpretable.
    """

    cleaned = [line.rstrip() for line in lines if line.strip()]

    if not cleaned:
        return []

    block = "\n".join(cleaned)

    if len(block) <= chunk_size:
        return [block]

    header = cleaned[0]
    pieces = []
    current = [header]

    for row in cleaned[1:]:

        candidate = "\n".join(current + [row])

        if len(current) > 1 and len(candidate) > chunk_size:
            pieces.append("\n".join(current))
            current = [header, row]
        else:
            current.append(row)

    if current:
        pieces.append("\n".join(current))

    return pieces


def block_pieces(kind, lines, chunk_size):
    """
    Turn a block into pieces the chunker will not split
    mid-structure.
    """

    if kind == "table":
        return table_pieces(lines, chunk_size)

    if kind == "list":

        pieces = []

        for line in lines:

            item = line.strip()

            if len(item) > chunk_size:
                pieces.extend(
                    split_long_sentence(item, chunk_size)
                )
            elif item:
                pieces.append(item)

        return pieces

    # Plain text: join wrapped lines, then split on
    # sentence boundaries and split any oversized ones.

    paragraph = " ".join(line.strip() for line in lines)
    pieces = []

    for sentence in split_into_sentences(paragraph):

        if len(sentence) > chunk_size:
            pieces.extend(
                split_long_sentence(sentence, chunk_size)
            )
        else:
            pieces.append(sentence)

    return pieces


def combine_pieces(pieces, chunk_size, chunk_overlap):
    """
    Greedily combine pieces into chunks with sentence
    overlap. Newlines are preserved so tables and lists
    keep their row/column structure.
    """

    chunks = []
    current = []

    for piece in pieces:

        piece = piece.strip()

        if not piece:
            continue

        if current:

            candidate = "\n".join(current + [piece])

            if len(candidate) > chunk_size:

                chunks.append("\n".join(current))

                # Sentence-based overlap

                overlap = []
                overlap_length = 0

                for previous in reversed(current):

                    required = (
                        len(previous)
                        + (1 if overlap else 0)
                    )

                    if overlap_length + required > chunk_overlap:
                        break

                    overlap.insert(0, previous)
                    overlap_length += required

                current = overlap

                while current and len(
                    "\n".join(current + [piece])
                ) > chunk_size:
                    current.pop(0)

        # An atomic piece (e.g. a single very wide table
        # row) that is larger than chunk_size is emitted
        # on its own rather than truncated.

        if not current and len(piece) > chunk_size:
            chunks.append(piece)
            continue

        current.append(piece)

    if current:
        chunks.append("\n".join(current))

    return [chunk.strip() for chunk in chunks if chunk.strip()]


def create_chunks(documents, chunk_size=500, chunk_overlap=100):

    chunks = []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size"
        )

    for document in documents:

        text = document["text"].strip()

        source = document["source"]
        page = document["page"]

        if not text:
            continue

        pieces = []

        for kind, lines in split_into_blocks(text):
            pieces.extend(
                block_pieces(kind, lines, chunk_size)
            )

        for chunk_text in combine_pieces(
            pieces,
            chunk_size,
            chunk_overlap
        ):

            chunks.append({
                "text": chunk_text,
                "source": source,
                "page": page
            })

    return chunks

import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_DIR = Path("data/extracted")
OUTPUT_DIR = Path("data/chunks")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"


# ------------------------------------------------
# TEXT CLEANING
# ------------------------------------------------

def clean_text(text):

    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(
        r"\n\s*\n+",
        "\n\n",
        text
    )

    # Remove isolated page numbers
    text = re.sub(
        r"\n\s*\d+\s*\n",
        "\n",
        text
    )

    text = re.sub(
        r"\s+([,.!?;:])",
        r"\1",
        text
    )

    return text.strip()


# ------------------------------------------------
# TITLE
# ------------------------------------------------

def extract_title(text, filename):

    lines = [
        line.strip()
        for line in text.split("\n")
        if line.strip()
    ]

    if lines:
        return lines[0]

    return filename.replace(".json", "")


# ------------------------------------------------
# YEAR
# ------------------------------------------------

def extract_year(text):

    years = re.findall(
        r"\b(20\d{2})\b",
        text[:5000]
    )

    if years:
        return int(years[0])

    return None


# ------------------------------------------------
# CHUNKER
# ------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


# ------------------------------------------------
# MAIN
# ------------------------------------------------

def main():

    json_files = list(INPUT_DIR.glob("*.json"))

    print(f"Found {len(json_files)} papers")

    total_chunks = 0

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output:

        for paper_index, json_file in enumerate(
            json_files,
            start=1
        ):

            try:

                with open(
                    json_file,
                    "r",
                    encoding="utf-8"
                ) as f:

                    data = json.load(f)

                filename = data["filename"]

                paper_id = Path(filename).stem

                # ------------------------------------
                # Combine first page for metadata
                # ------------------------------------

                full_text = "\n".join(
                    page["text"]
                    for page in data["pages"]
                )

                title = extract_title(
                    full_text,
                    filename
                )

                year = extract_year(
                    full_text
                )

                paper_chunks = 0

                # ------------------------------------
                # Process EVERY PAGE
                # ------------------------------------

                for page_data in data["pages"]:

                    page_number = page_data["page"]

                    page_text = clean_text(
                        page_data["text"]
                    )

                    if not page_text:
                        continue

                    chunks = splitter.split_text(
                        page_text
                    )

                    for chunk_index, chunk in enumerate(
                        chunks
                    ):

                        chunk_id = (
                            f"{paper_id}"
                            f"_p{page_number}"
                            f"_chunk{chunk_index:03d}"
                        )

                        chunk_data = {

                            "chunk_id": chunk_id,

                            "paper_id": paper_id,

                            "title": title,

                            "year": year,

                            "source": filename,

                            "page": page_number,

                            "chunk_index": chunk_index,

                            "text": chunk
                        }

                        output.write(
                            json.dumps(
                                chunk_data,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        paper_chunks += 1
                        total_chunks += 1

                print(
                    f"[{paper_index}/{len(json_files)}] "
                    f"{paper_id} → "
                    f"{paper_chunks} chunks"
                )

            except Exception as e:

                print(
                    f"[ERROR] {json_file.name}: {e}"
                )

    print("\n==============================")
    print("Chunking complete")
    print("==============================")
    print(f"Papers : {len(json_files)}")
    print(f"Chunks : {total_chunks}")
    print(f"Output : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
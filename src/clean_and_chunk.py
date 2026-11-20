import fitz
import json
from pathlib import Path


PDF_DIR = Path("data/papers")
OUTPUT_DIR = Path("data/extracted")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


for pdf_file in PDF_DIR.glob("*.pdf"):

    print(f"Processing: {pdf_file.name}")

    try:
        doc = fitz.open(pdf_file)

        pages = []

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text")

            pages.append({
                "page": page_number,
                "text": text
            })

        data = {
            "filename": pdf_file.name,
            "num_pages": len(doc),
            "pages": pages
        }

        output_file = OUTPUT_DIR / f"{pdf_file.stem}.json"

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(
            f"  ✓ {len(doc)} pages extracted"
        )

        doc.close()

    except Exception as e:

        print(f"  ✗ Error: {e}")
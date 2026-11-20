import fitz  # PyMuPDF
from pathlib import Path
import json


# Input and output directories
PDF_DIR = Path("data/papers")
OUTPUT_DIR = Path("data/extracted")

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_text_from_pdf(pdf_path):
    """Extract text from a single PDF."""

    doc = fitz.open(pdf_path)

    pages = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")

        pages.append({
            "page": page_num,
            "text": text
        })

    doc.close()

    return pages


def main():

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    successful = 0
    failed = 0

    for i, pdf_path in enumerate(pdf_files, start=1):

        print(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_path.name}")

        try:

            pages = extract_text_from_pdf(pdf_path)

            # Combine all page text
            full_text = "\n\n".join(
                page["text"] for page in pages
            )

            # Save as JSON
            output_path = OUTPUT_DIR / f"{pdf_path.stem}.json"

            data = {
                "filename": pdf_path.name,
                "num_pages": len(pages),
                "text": full_text
            }

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            successful += 1

            print(f"   ✓ Extracted {len(pages)} pages")

        except Exception as e:

            failed += 1
            print(f"   ✗ Failed: {e}")

    print("\n" + "=" * 50)
    print("EXTRACTION COMPLETE")
    print("=" * 50)

    print(f"Successful : {successful}")
    print(f"Failed     : {failed}")
    print(f"Output     : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
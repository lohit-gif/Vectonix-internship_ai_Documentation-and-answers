"""Test helpers for generating real PDF, scanned PDF, and TXT fixtures."""

from pathlib import Path

try:
    from pypdf import PdfWriter
    from pypdf.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        NumberObject,
    )
except ImportError:
    from PyPDF2 import PdfWriter
    from PyPDF2.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        NumberObject,
    )


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def add_text_page(writer: PdfWriter, lines: list[str] | None) -> None:
    """Append a page with extractable text lines, or a blank page if lines is None."""
    writer.add_blank_page(width=612, height=792)
    if lines is None:
        return
    page = writer.pages[-1]

    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )

    commands = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
    for idx, line in enumerate(lines):
        escaped = _escape_pdf_text(line)
        commands.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
    commands.append("ET")

    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)


def add_scanned_image_page(writer: PdfWriter) -> None:
    """Append an image-only PDF page with no text operators (simulates scanned PDF)."""
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[-1]

    # Minimal 1x1 grayscale image XObject.
    img_stream = DecodedStreamObject()
    img_stream.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceGray"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    img_stream.set_data(b"\xff")
    img_ref = writer._add_object(img_stream)

    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Im1"): img_ref})}
    )
    content = DecodedStreamObject()
    content.set_data(b"q 612 0 0 792 0 0 cm /Im1 Do Q")
    page[NameObject("/Contents")] = writer._add_object(content)


def create_pdf_file(
    destination: Path,
    page_specs: list[list[str] | None],
    scanned_pages: int = 0,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a PDF file with text pages, blank pages, and/or scanned image pages."""
    writer = PdfWriter()
    for lines in page_specs:
        add_text_page(writer, lines)
    for _ in range(scanned_pages):
        add_scanned_image_page(writer)
    if metadata:
        writer.add_metadata(metadata)
    with destination.open("wb") as handle:
        writer.write(handle)
    return destination

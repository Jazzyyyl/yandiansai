from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "04技术论文" / "赛题三_技术论文_YOLO11n飞腾CPU高效推理.docx"
TARGET = Path(__file__).resolve().parents[1] / "reference_materials" / "initial_paper_extracted.txt"


def main() -> None:
    doc = Document(SOURCE)
    lines: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            lines.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
            lines.append("\t".join(cells))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("\n\n".join(lines), encoding="utf-8")
    print(f"Extracted {len(lines)} blocks to {TARGET}")


if __name__ == "__main__":
    main()

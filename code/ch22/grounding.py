"""Generate original receipt fixtures and check externally supplied grounded answers.

This harness tests grading rules. It contains no OCR or vision model.
"""

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def intersection_over_union(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - overlap
    return overlap / union if union > 0 else 0.0


def evaluate(answer, expected, readable=True):
    if not isinstance(answer, dict):
        return {"valid_answer": False, "grounded": False}
    if not readable:
        return {"abstention_correct": answer.get("abstain") is True}
    exact = answer.get("text") == expected["text"]
    box = answer.get("bbox", [0, 0, 0, 0])
    valid_box = (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(value) in (int, float) and math.isfinite(value) for value in box)
        and box[2] > box[0]
        and box[3] > box[1]
    )
    if not valid_box:
        return {"exact_text": exact, "box_iou": 0.0, "grounded": False}
    overlap = intersection_over_union(box, expected["bbox"])
    return {
        "exact_text": exact,
        "box_iou": overlap,
        "grounded": exact and overlap >= 0.5,
    }


def main():
    directory = Path(__file__).parent / "receipt-fixtures"
    directory.mkdir(exist_ok=True)
    # The companion repository carries its own licensed fixture font.
    font_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "fonts"
        / "JetBrainsMono-Regular.ttf"
    )
    font = ImageFont.truetype(str(font_path), 28)
    image = Image.new("RGB", (600, 700), "white")
    draw = ImageDraw.Draw(image)
    rows = [
        ("SYNTHETIC RECEIPT", 60),
        ("Fixture R-001", 115),
        ("ITEM       QTY     AMOUNT", 205),
        ("Notebook     2       9.00", 270),
        ("Pencil       1       3.00", 325),
        ("TOTAL               12.00", 445),
        ("Amounts in example units", 560),
    ]
    regions = []
    for text, y in rows:
        draw.text((45, y), text, font=font, fill="black")
        regions.append(
            {"text": text, "bbox": list(draw.textbbox((45, y), text, font=font))}
        )
    image.save(directory / "receipt.png")
    image.filter(ImageFilter.GaussianBlur(18)).save(directory / "receipt-blurred.png")
    gold = {
        "id": "R-001",
        "synthetic": True,
        "size": [600, 700],
        "regions": regions,
        "total": {"text": "12.00", "bbox": regions[5]["bbox"]},
        "blurred_expected": "abstain",
    }
    (directory / "gold.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    correct = evaluate(gold["total"], gold["total"])
    wrong = evaluate({"text": "9.00", "bbox": regions[3]["bbox"]}, gold["total"])
    wrong_region = evaluate(
        {"text": "12.00", "bbox": regions[3]["bbox"]}, gold["total"]
    )
    assert correct["grounded"]
    assert not wrong["grounded"]
    assert not wrong_region["grounded"]
    assert not evaluate({"text": "12.00", "bbox": "invalid"}, gold["total"])["grounded"]
    assert not evaluate(
        {"text": "12.00", "bbox": [0, 0, float("nan"), 9]}, gold["total"]
    )["grounded"]
    assert evaluate({"abstain": True}, gold["total"], readable=False)[
        "abstention_correct"
    ]
    assert not evaluate({"text": "12.00"}, gold["total"], readable=False)[
        "abstention_correct"
    ]
    print(
        json.dumps(
            {"fixture": "R-001", "grader_checks": "passed", "model_evaluated": False}
        )
    )


if __name__ == "__main__":
    main()

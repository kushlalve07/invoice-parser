from dotenv import load_dotenv
load_dotenv()

import re
import easyocr
from PIL import Image
from pathlib import Path

from pipeline.preprocess import preprocess_image, get_image_quality_score
from pipeline.llm_extractor import extract_invoice_fields, extract_via_vision_llm
from pipeline.schema import validate_invoice

reader = easyocr.Reader(['en'], gpu=False)

# Thresholds — tune these after testing
OCR_CONFIDENCE_THRESHOLD  = 0.6
IMAGE_QUALITY_THRESHOLD   = 0.3
MAX_VALIDATION_RETRIES    = 2


def clean_ocr_number(text: str) -> str:
    text = re.sub(r'(\d+\.\d*)C\b', lambda m: m.group(1) + '0', text)
    text = re.sub(r'(\d+)\s*OC\b', r'\1.00', text)
    text = re.sub(r'(\d+),(\d{2})\b', r'\1.\2', text)
    text = re.sub(r'(\d+)[,.]CC\b', r'\1.00', text)
    return text


def clean_regions(regions: list[dict]) -> list[dict]:
    for r in regions:
        if r["section"] in ["table", "totals"]:
            r["text"] = clean_ocr_number(r["text"])
    return regions


def run_ocr(image_path: str) -> tuple[list[dict], float]:
    image = Image.open(image_path)
    img_height = image.size[1]
    results = reader.readtext(image_path)

    regions = []
    for (bbox, text, confidence) in results:
        x_coords = [p[0] for p in bbox]
        y_coords = [p[1] for p in bbox]
        x1, y1 = int(min(x_coords)), int(min(y_coords))
        x2, y2 = int(max(x_coords)), int(max(y_coords))

        y_center = (y1 + y2) / 2
        relative_pos = y_center / img_height

        if relative_pos < 0.33:
            section = "header"
        elif relative_pos < 0.75:
            section = "table"
        else:
            section = "totals"

        regions.append({
            "text": text,
            "confidence": round(confidence, 2),
            "bbox": [x1, y1, x2, y2],
            "section": section
        })

    avg_conf = sum(r["confidence"] for r in regions) / len(regions) if regions else 0
    return regions, round(avg_conf, 2)


def extract_with_retry(regions: list[dict], image_path: str, attempt: int = 1) -> dict:
    raw = extract_invoice_fields(regions)
    invoice = validate_invoice(raw)

    if invoice.confidence_flags and attempt <= MAX_VALIDATION_RETRIES:
        print(f"  Validation issues found — retrying ({attempt}/{MAX_VALIDATION_RETRIES})")

        feedback = "\n".join(invoice.confidence_flags)
        regions_with_feedback = regions + [{
            "text": f"CORRECTION NEEDED: {feedback}",
            "confidence": 1.0,
            "bbox": [0, 0, 0, 0],
            "section": "header"
        }]

        return extract_with_retry(regions_with_feedback, image_path, attempt + 1)

    return invoice.model_dump()


def fix_line_item_quantities(invoice_dict: dict) -> dict:
    fixed_items = []
    any_fixed = False

    for item in invoice_dict.get("line_items", []):
        total      = item.get("total")
        unit_price = item.get("unit_price")
        quantity   = item.get("quantity")

        if total and unit_price and unit_price > 0 and quantity and quantity > 0:
            correct_total = round(quantity * unit_price, 2)
            derived_qty   = total / unit_price
            rounded_qty   = round(derived_qty)

            if rounded_qty > 0 and abs(derived_qty - rounded_qty) < 0.05:
                if rounded_qty != quantity:
                    item["quantity"] = rounded_qty
                    any_fixed = True
                elif abs(correct_total - total) > 0.05:
                    item["total"] = correct_total
                    any_fixed = True
            else:
                if abs(correct_total - total) <= 5.0:
                    item["total"] = correct_total
                    any_fixed = True

        fixed_items.append(item)

    invoice_dict["line_items"] = fixed_items

    if any_fixed:
        new_subtotal = round(sum(round(i.get("total", 0), 2) for i in fixed_items), 2)
        invoice_dict["subtotal"] = new_subtotal

    return invoice_dict


def process_document(image_path: str) -> dict:
    steps_taken = []

    # Agent decision 1: check image quality
    quality_score = get_image_quality_score(image_path)
    print(f"Image quality score: {quality_score}")

    if quality_score < IMAGE_QUALITY_THRESHOLD:
        print("Decision: Image too blurry → using vision LLM directly")
        steps_taken.append("low_quality_image_vision_llm_fallback")

        raw     = extract_via_vision_llm(image_path)
        invoice = validate_invoice(raw)
        fixed   = fix_line_item_quantities(invoice.model_dump())

        return {
            **fixed,
            "agent_steps": steps_taken,
            "image_quality_score": quality_score,
            "ocr_confidence": None,
            "extraction_method": "vision_llm_direct"
        }

    # Agent decision 2: run OCR and check confidence
    print("Decision: Running OCR...")
    regions, avg_confidence = run_ocr(image_path)
    steps_taken.append("ocr_attempted")
    print(f"OCR confidence: {avg_confidence}")

    if avg_confidence < OCR_CONFIDENCE_THRESHOLD:
        print("Decision: Low OCR confidence → preprocessing image")
        steps_taken.append("preprocessing_applied")

        preprocessed_path = preprocess_image(image_path)
        regions, avg_confidence = run_ocr(preprocessed_path)
        print(f"OCR confidence after preprocessing: {avg_confidence}")

        if avg_confidence < OCR_CONFIDENCE_THRESHOLD:
            print("Decision: Still low → vision LLM fallback")
            steps_taken.append("vision_llm_fallback_after_preprocessing")

            raw     = extract_via_vision_llm(image_path)
            invoice = validate_invoice(raw)
            fixed   = fix_line_item_quantities(invoice.model_dump())

            return {
                **fixed,
                "agent_steps": steps_taken,
                "image_quality_score": quality_score,
                "ocr_confidence": avg_confidence,
                "extraction_method": "vision_llm_fallback"
            }
        else:
            steps_taken.append("preprocessing_improved_ocr")
    else:
        steps_taken.append("ocr_confidence_sufficient")

    # Agent decision 3: extract with LLM and validate
    print("Decision: Extracting with LLM...")
    steps_taken.append("llm_extraction")

    regions = clean_regions(regions)
    result  = extract_with_retry(regions, image_path)
    result  = fix_line_item_quantities(result)

    return {
        **result,
        "agent_steps": steps_taken,
        "image_quality_score": quality_score,
        "ocr_confidence": avg_confidence,
        "extraction_method": "ocr_llm_pipeline"
    }


if __name__ == "__main__":
    import json, sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test_img/7.jpg"
    result = process_document(image_path)
    print(json.dumps(result, indent=2))
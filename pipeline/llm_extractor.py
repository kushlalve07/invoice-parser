from dotenv import load_dotenv
load_dotenv()
from groq import Groq
import json, hashlib, pathlib, os
import re
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

CACHE = pathlib.Path("cache/llm_responses")
CACHE.mkdir(parents=True, exist_ok=True)

def extract_via_vision_llm(image_path: str) -> dict:
    """
    Fallback for when OCR quality is too low.
    Sends the raw image directly to Groq's vision model.
    """
    import base64

    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    # Detect image type
    ext = image_path.split(".")[-1].lower()
    media_type = "image/jpeg" if ext in ["jpg", "jpeg"] else "image/png"

    prompt = """
    You are an invoice parser. Extract all information from this invoice image.
    Return ONLY valid JSON with this schema, no markdown, no explanation:
    {
      "vendor_name": "",
      "invoice_number": "",
      "date": "",
      "cashier": "",
      "line_items": [
        {"description": "", "quantity": 0, "unit_price": 0.0, "total": 0.0}
      ],
      "subtotal": 0.0,
      "rounding_adjustment": 0.0,
      "grand_total": 0.0,
      "cash_given": 0.0,
      "change": 0.0,
      "currency": ""
    }
    """

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",  # Groq's vision model
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{image_data}"
                    }
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }],
        temperature=0.0
    )

    raw = response.choices[0].message.content.strip()
    result = clean_and_parse_json(raw)

    return result

TABLE_GUIDANCE = """
IMPORTANT RULES FOR LINE ITEMS:
- Each line item in an invoice table has: item code, description, quantity, unit price, total
- The quantity is NEVER always 1 — look carefully at the number in the Qty column
- Cross-check: quantity × unit_price should equal total for each line item
- If total = 15.00 and unit_price = 7.50, then quantity MUST be 2
- If total = 5.00 and unit_price = 1.00, then quantity MUST be 5
- Always derive quantity as: round(total / unit_price) when OCR is ambiguous
- Never assume quantity is 1 unless total equals unit_price exactly
"""

def extract_invoice_fields(regions: list[dict], feedback: str = None) -> dict:

    # Group text by section
    header_text = " | ".join(
        r["text"] for r in regions if r["section"] == "header"
    )
    table_text = " | ".join(
        r["text"] for r in regions if r["section"] == "table"
    )
    totals_text = " | ".join(
        r["text"] for r in regions if r["section"] == "totals"
    )

    prompt = f"""
        You are an invoice parser. Below is raw OCR text extracted from a receipt.
        The text may have errors and typos due to low OCR quality — use context to correct
        and interpret it.
        
        {TABLE_GUIDANCE}
        
        HEADER SECTION (company info, invoice number, date):
        {header_text}
        
        TABLE SECTION (line items, quantities, prices):
        {table_text}
        
        TOTALS SECTION (subtotal, tax, grand total):
        {totals_text}
        
        Return ONLY a valid JSON object with this exact schema.
        No markdown, no explanation, no preamble whatsoever:
        
        {{
          "vendor_name": "",
          "invoice_number": "",
          "date": "",
          "cashier": "",
          "line_items": [
            {{
              "description": "",
              "quantity": 0,
              "unit_price": 0.0,
              "total": 0.0
            }}
          ],
          "subtotal": 0.0,
          "rounding_adjustment": 0.0,
          "grand_total": 0.0,
          "cash_given": 0.0,
          "change": 0.0,
          "currency": ""
        }}
        
        Rules:
        - Fix obvious OCR errors (e.g. '0' vs 'O', '1' vs 'I')
        - If a field cannot be determined, use null
        - All amounts should be floats
        - Date format: DD/MM/YYYY
        - DERIVE quantity from total/unit_price if OCR is unclear
        """

    # Only use cache if there's no feedback (first attempt)
    if not feedback:
        cache_key = hashlib.md5(prompt.encode()).hexdigest()
        cache_file = CACHE / f"{cache_key}.json"
        if cache_file.exists():
            print("Using cached response")
            return json.loads(cache_file.read_text())

    # Add feedback to prompt if retrying
    if feedback:
        prompt += f"\n\nPREVIOUS ATTEMPT HAD THESE ISSUES — FIX THEM:\n{feedback}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )

    raw = response.choices[0].message.content.strip()
    result = clean_and_parse_json(raw)

    # Only cache first-attempt responses
    if not feedback:
        cache_file.write_text(json.dumps(result, indent=2))

    return result

def clean_and_parse_json(raw: str) -> dict:
    """
    Robustly parses LLM output that may have JSON formatting issues.
    """
    # Strip markdown fences
    raw = raw.replace("```json", "").replace("```", "").strip()
    
    # First attempt — direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    
    # Second attempt — extract just the JSON object
    try:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except json.JSONDecodeError:
        pass
    
    # Third attempt — ask Groq to fix its own output
    fix_prompt = f"""
    The following JSON is malformed. Fix it and return ONLY valid JSON, nothing else:

    {raw}
    """
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": fix_prompt}],
        temperature=0.0
    )
    fixed = response.choices[0].message.content.strip()
    fixed = fixed.replace("```json", "").replace("```", "").strip()
    return json.loads(fixed)


if __name__ == "__main__":
    with open("regions.json") as f:
        regions = json.load(f)

    result = extract_invoice_fields(regions)
    print(json.dumps(result, indent=2))

    with open("extracted_invoice.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nSaved extracted_invoice.json")
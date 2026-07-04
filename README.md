# InvoiceIQ : An Agentic Invoice Parser

An agentic document extraction pipeline that autonomously decides 
the best strategy to extract structured data from invoice images.

## Pipeline Architecture
Image → Quality Check → OCR (EasyOCR) → LLM (Groq Llama 3.3) 
     → Pydantic Validation → Structured JSON

## Agentic Features
- Auto-detects image quality and routes accordingly
- Preprocesses low-confidence OCR images automatically  
- Falls back to Vision LLM for unreadable images
- Validation-driven retry loop with feedback
- Mathematical correction of line item quantities

## Stack
- OCR: EasyOCR
- LLM: Groq Llama 3.3 70B
- Validation: Pydantic v2
- Backend: FastAPI
- Frontend: Streamlit

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your GROQ_API_KEY
uvicorn api:app --reload  # terminal 1
streamlit run app.py      # terminal 2
```

## Evaluation
Evaluated on SROIE benchmark — results in report/

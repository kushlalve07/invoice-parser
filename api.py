from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pathlib import Path
import tempfile, shutil

from pipeline.orchestrator import process_document

app = FastAPI(title="Invoice Parser API")

@app.get("/health")
def health():
    return {"status": "ok", "model": "llama-3.3-70b-versatile"}

@app.post("/parse")
async def parse_invoice(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = process_document(tmp_path)
        return JSONResponse({"success": True, "data": result})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
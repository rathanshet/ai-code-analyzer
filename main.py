from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
from analyzer import get_llm_analysis, run_ruff
from pathlib import Path

app = FastAPI(title="CodeForge AI - Code Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    code: str
    language: str = "python"


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    if not request.code.strip():
        raise HTTPException(status_code=400, detail="Code cannot be empty")

    result = get_llm_analysis(request.code, request.language)

    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])

    # Append real Ruff static analysis for Python
    if request.language.lower() == "python":
        ruff_issues = run_ruff(request.code)
        result["static_analysis"] = ruff_issues
        # Merge Ruff issues into bugs (avoiding duplicates)
        existing_lines = {b.get("line") for b in result.get("bugs", [])}
        for issue in ruff_issues:
            if issue["line"] not in existing_lines:
                result["bugs"].append({
                    "line": issue["line"],
                    "severity": issue["severity"],
                    "message": f"[{issue['code']}] {issue['message']}",
                    "category": "Static Analysis"
                })

    return {"status": "success", "analysis": result}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...), language: str = Form(None)):
    try:
        content = await file.read()
        code = content.decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read file as UTF-8 text")

    ext = Path(file.filename).suffix.lower().replace(".", "")
    lang_map = {
        "py": "python", "js": "javascript", "ts": "typescript",
        "java": "java", "go": "go", "cpp": "cpp", "c": "c", "rs": "rust"
    }
    lang = language or lang_map.get(ext, "python")

    result = get_llm_analysis(code, lang, file.filename)
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])

    if lang == "python":
        ruff_issues = run_ruff(code)
        result["static_analysis"] = ruff_issues

    return {"status": "success", "analysis": result, "filename": file.filename, "code": code}


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

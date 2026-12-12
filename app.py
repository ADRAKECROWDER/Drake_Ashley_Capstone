"""Inference-only entry point. Loads a trusted fitted pipeline once."""
import os
from pathlib import Path
from src.service import create_app
ROOT = Path(__file__).resolve().parent
app = create_app(ROOT / "artifacts" / "model.joblib")

@app.get("/release")
def release():
    return {"commit": os.environ.get("RELEASE_SHA", "local")}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
# Release update: confirms a new commit reaches EC2.

from fastapi import FastAPI, UploadFile, File, HTTPException
from rag_pipeline import RAGQASystem
import os
import shutil

app = FastAPI(title="RAG Q&A API")
rag = RAGQASystem()


@app.get("/")
def read_root():
    return {"status": "RAG Q&A System is running"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF to the knowledge base"""
    try:
        # Save file
        file_path = f"./uploads/{file.filename}"
        os.makedirs("./uploads", exist_ok=True)
        
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Add to RAG
        chunks_added = rag.add_document(file_path)
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_added": chunks_added
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/query")
def query_rag(question: str):
    """Query the RAG system"""
    try:
        result = rag.query(question)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

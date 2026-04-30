from fastapi import FastAPI
from app.api.endpoints import upload

app = FastAPI(title="RAGnarok API", version="1.0.0")
app.include_router(upload.router, tags=["Upload"])

@app.get("/")
def root():
    return {"message": "Welcome to RAGnarok API"}
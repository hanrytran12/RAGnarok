from fastapi import FastAPI
from app.api.endpoints import upload, chat

app = FastAPI(title="RAGnarok API", version="1.0.0")
app.include_router(upload.router, tags=["Upload"])
app.include_router(chat.router, tags=["Chat"])

@app.get("/")
def root():
    return {"message": "Welcome to RAGnarok API"}
import uvicorn
from fastapi import FastAPI
from app.api.v1.endpoints import router as api_router
from app.core.logging import setup_logging

setup_logging()

app = FastAPI(
    title="LLM Summarization Service", 
    version="1.0"
)

app.include_router(
    api_router, 
    prefix="/v1", 
    tags=["summarization"]
)

@app.get("/")
async def root():
    return {
        "message": "Welcome to the LLM Summarization Service!"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

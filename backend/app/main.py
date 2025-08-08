from fastapi import FastAPI
from app.api.v1 import router as v1_router

app = FastAPI(title="TrainSmart API")
app.include_router(v1_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"status": "ok", "service": "TrainSmart"}

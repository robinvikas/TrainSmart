from fastapi import APIRouter, UploadFile, File
from app.services.detector import run_detection_on_video
from app.services.predictor import predict_trajectory_from_track
from app.api.schemas import PredictionResponse

router = APIRouter()

@router.post("/analyze", response_model=PredictionResponse)
async def analyze_video(file: UploadFile = File(...)):
    content = await file.read()
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(content)
    tracks = run_detection_on_video(tmp_path)
    prediction = predict_trajectory_from_track(tracks)
    return prediction

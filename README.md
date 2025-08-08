# TrainSmart

TrainSmart tracks a cricket ball from video frames, runs a tracker to estimate the 2D trajectory, and predicts the short-term future path.

## Quickstart (development)

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Run tests:
```bash
pytest
```


## Models

Place YOLO and LSTM model files into the `models/` directory or set `YOLO_MODEL_PATH` and `LSTM_MODEL_PATH` environment variables. Example:

```bash
# download example yolov8s weights
mkdir -p models
curl -L -o models/yolov8s.pt https://ultralytics.com/assets/ultralytics/yolov8s.pt

# (optional) train LSTM using ml/train.py and copy models/lstm_predictor.pt here
```

## Notes on running with GPU
- Ensure you install a CUDA-enabled PyTorch wheel matching your CUDA version.
- The `backend/requirements.txt` includes `ultralytics` which will enable YOLOv8 inference.

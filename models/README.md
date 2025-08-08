
# models/

This directory is intended to hold pre-trained models for the TrainSmart app.

- `yolov8s.pt` (or custom YOLO model): place your YOLOv8 weights here or set `YOLO_MODEL_PATH` env variable pointing to the file.
  Download example: `curl -L -o models/yolov8s.pt https://ultralytics.com/assets/ultralytics/yolov8s.pt`

- `lstm_predictor.pt`: trained LSTM predictor Torch weights saved via `torch.save(model.state_dict(), 'lstm_predictor.pt')`.
  Place the file here or set `LSTM_MODEL_PATH` env variable.

Notes:
- If no YOLO model is available the server will fall back to the dummy detector.
- If no LSTM model is present the server will fall back to the quadratic heuristic predictor.

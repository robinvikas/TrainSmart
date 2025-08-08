import numpy as np
import os
from typing import List, Dict
import torch
from torch import nn
from loguru import logger

MODEL_PATH = os.getenv("LSTM_MODEL_PATH", "/models/lstm_predictor.pt")
SEQ_LEN = 10  # default sequence length for model input

class LSTMPredictorModel(nn.Module):
    def __init__(self, input_size=2, hidden=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out)  # returns sequence of preds

# Try to load trained LSTM model
_lstm_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if os.path.exists(MODEL_PATH):
    try:
        _lstm_model = LSTMPredictorModel()
        _lstm_model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
        _lstm_model.to(_device)
        _lstm_model.eval()
        logger.info(f"Loaded LSTM model from {MODEL_PATH}")
    except Exception as e:
        logger.warning(f"Failed to load LSTM model: {e}")
        _lstm_model = None
else:
    logger.info("No LSTM model found; using heuristic predictor. Set LSTM_MODEL_PATH env or place model at /models/lstm_predictor.pt to enable.")

def predict_with_lstm(tracks: List[Dict], horizon_seconds: float = 1.0, steps: int = 10):
    if _lstm_model is None:
        return None
    # Use last SEQ_LEN points to predict autoregressively
    seq = np.array([[p['x'], p['y']] for p in tracks], dtype=np.float32)
    if len(seq) < 2:
        return None
    # normalize times? For now assume pixel-space prediction; time steps uniform
    # Build rolling window
    seq_len = min(SEQ_LEN, len(seq))
    cur = seq[-seq_len:].copy()
    preds = []
    with torch.no_grad():
        for _ in range(steps):
            inp = torch.tensor(cur[np.newaxis, :, :], dtype=torch.float32).to(_device)
            out = _lstm_model(inp)  # shape (1, seq_len, 2)
            next_pt = out[0, -1].cpu().numpy()  # last output
            preds.append({'x': float(next_pt[0]), 'y': float(next_pt[1]), 't': float(tracks[-1]['t'] + (_+1) * (horizon_seconds/steps))})
            # append and slide window
            cur = np.vstack([cur, next_pt])
            if len(cur) > seq_len:
                cur = cur[-seq_len:]
    return preds

def predict_trajectory_from_track(tracks: List[Dict], horizon_seconds: float = 1.0, steps: int = 10):
    # Try LSTM predictor first
    lstm_preds = predict_with_lstm(tracks, horizon_seconds, steps)
    if lstm_preds is not None and len(lstm_preds) > 0:
        return {"predicted_points": lstm_preds, "metadata": {"model": "lstm_autoregressive", "input_points": len(tracks)}}

    # Fallback: quadratic fit
    if len(tracks) < 3:
        return {"predicted_points": [], "metadata": {"reason": "insufficient_data"}}

    ts = np.array([p['t'] for p in tracks])
    xs = np.array([p['x'] for p in tracks])
    ys = np.array([p['y'] for p in tracks])
    try:
        coef_x = np.polyfit(ts, xs, 2)
        coef_y = np.polyfit(ts, ys, 2)
    except Exception as e:
        logger.warning(f"polyfit failed: {e}")
        return {"predicted_points": [], "metadata": {"reason": "polyfit_failed"}}

    t_last = ts[-1]
    t_future = np.linspace(t_last, t_last + horizon_seconds, steps+1)[1:]
    pred_x = np.polyval(coef_x, t_future)
    pred_y = np.polyval(coef_y, t_future)
    pred_points = [{'x': float(x), 'y': float(y), 't': float(t)} for x, y, t in zip(pred_x, pred_y, t_future)]
    return {"predicted_points": pred_points, "metadata": {"model": "quadratic_fit", "input_points": len(tracks)}}

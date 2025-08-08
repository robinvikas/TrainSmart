"""
tools/run_example.py

Quick local runner to process a sample video and print predictions.
Usage:
    python tools/run_example.py /path/to/video.mp4
"""
import sys
from backend.app.services.detector import run_detection_on_video
from backend.app.services.predictor import predict_trajectory_from_track

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/run_example.py /path/to/video.mp4")
        sys.exit(1)
    video = sys.argv[1]
    print("Running detection on:", video)
    tracks = run_detection_on_video(video)
    print("Detected track points:", len(tracks))
    pred = predict_trajectory_from_track(tracks)
    print("Prediction metadata:", pred.get("metadata"))
    for p in pred.get("predicted_points", [])[:5]:
        print(p)

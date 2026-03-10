# One Click — Video to Hashtags & Virality (prototype)

Overview
- App title: one click
- Input: video file upload
- Outputs: hashtags, virality score + time-series graph, thumbnail, multi-language-ready structure

Quick start

1. Create and activate a virtual environment (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the server:

```powershell
uvicorn app:app --reload --port 8000
```

3. Open http://127.0.0.1:8000 in your browser and upload a video.

Notes
- This is a minimal prototype. The `processor` contains simple heuristic-based analysis (thumbnail extraction, motion-based virality heuristic, and simple hashtag heuristics). Replace with ML models (ASR, vision-language, translation) for production.
- Requires `ffmpeg` on PATH for some video/audio workflows if you extend audio processing.

Architecture
video upload -> video analysis engine (`processor.py`) -> content understanding -> outputs

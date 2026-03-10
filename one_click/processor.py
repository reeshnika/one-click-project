import os
import uuid
import cv2
import numpy as np
import ai


def create_image_thumbnail(image_path, out_dir="static/thumbnails", max_size=(640,360)):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise RuntimeError("Could not read image for thumbnail")
    h, w = img.shape[:2]
    scale = min(max_size[0] / w, max_size[1] / h, 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    thumb = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    fname = f"{uuid.uuid4().hex}.jpg"
    path = os.path.join(out_dir, fname)
    cv2.imwrite(path, thumb)
    return path


def analyze_image(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError("Could not read image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # brightness
    brightness = float(np.mean(gray) / 255.0)
    # edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.sum(edges > 0) / edges.size)
    # colorfulness metric
    (B, G, R) = cv2.split(img.astype('float'))
    rg = np.absolute(R - G)
    yb = np.absolute(0.5 * (R + G) - B)
    std_root = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean_root = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    colorfulness = float(std_root + 0.3 * mean_root)
    return {
        'brightness': brightness,
        'edge_density': edge_density,
        'colorfulness': colorfulness,
    }


def compute_image_virality(meta):
    # Heuristic combining edge density (detail), colorfulness, and brightness
    e = meta.get('edge_density', 0)
    c = meta.get('colorfulness', 0)
    b = meta.get('brightness', 0)
    # normalize colorfulness roughly
    c_norm = np.tanh(c / 50.0)
    score = (e * 0.6 + c_norm * 0.3 + b * 0.1) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def process_image(path):
    # create thumbnail
    thumb = create_image_thumbnail(path)
    info = analyze_image(path)
    meta = {
        'brightness': info['brightness'],
        'edge_density': info['edge_density'],
        'colorfulness': info['colorfulness'],
    }
    # try AI keywords via any OCR/transcription not available; use ai.extract_keywords on filename as fallback
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    kws = ai.extract_keywords(name.replace('_', ' '), top_n=6)
    hashtags = heuristic_hashtags({
        'motion_score': meta.get('edge_density', 0) * 100.0,
        'duration_seconds': 0,
        'avg_energy': meta.get('colorfulness', 0) / 100.0,
        'transcript': ''
    })
    # merge with kws
    for k in kws:
        if k not in hashtags:
            hashtags.append(k)
    virality = compute_image_virality(meta)
    return {
        'thumbnail': thumb.replace('\\', '/'),
        'hashtags': hashtags,
        'virality_score': virality,
        'graph': [meta.get('edge_density', 0)],
        'meta': meta,
    }

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def extract_thumbnail(video_path, out_dir="static/thumbnails"):
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    if not success:
        cap.release()
        raise RuntimeError("Could not read first frame for thumbnail")
    thumb_name = f"{uuid.uuid4().hex}.jpg"
    thumb_path = os.path.join(out_dir, thumb_name)
    cv2.imwrite(thumb_path, frame)
    cap.release()
    return thumb_path

def analyze_motion(video_path, sample_rate=10, max_frames=150):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idxs = list(range(0, total_frames, sample_rate))[:max_frames]
    last_gray = None
    energies = []
    for idx in frame_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if not success:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if last_gray is not None:
            diff = cv2.absdiff(gray, last_gray)
            energies.append(float(np.mean(diff)))
        last_gray = gray
    cap.release()
    if not energies:
        energies = [0.0]
    energies = np.array(energies)
    # normalize to 0..1
    norm = (energies - energies.min()) / (energies.ptp() + 1e-9)
    timeline = norm.tolist()
    motion_score = float(np.clip(np.mean(norm) * 100.0, 0.0, 100.0))
    return {
        "timeline": timeline,
        "motion_score": motion_score,
        "samples": len(timeline),
        "fps": fps,
    }

def heuristic_hashtags(meta):
    tags = set()
    # motion-based
    if meta.get("motion_score", 0) > 40:
        tags.update(["#action", "#fast"])
    else:
        tags.update(["#calm", "#soothing"])
    # duration
    duration = meta.get("duration_seconds", 0)
    if duration > 60:
        tags.add("#longform")
    else:
        tags.add("#shortform")
    # energy
    avg_energy = meta.get("avg_energy", 0)
    if avg_energy > 0.5:
        tags.add("#intense")
    # viral
    if meta.get("motion_score", 0) > 60:
        tags.add("#viral")

    # try AI generator if available
    transcript = meta.get('transcript') or ''
    boost = bool(meta.get('boost'))
    try:
        generated = ai.generate_hashtags(transcript, meta=meta, top_n=12, boost=boost)
        # merge generated tags with heuristics, keep order from generated
        gen_set = [g for g in generated if isinstance(g, str)]
        for g in gen_set:
            tags.add(g)
    except Exception:
        # fallback: add extracted keywords
        try:
            kws = ai.extract_keywords(transcript, top_n=6)
            for k in kws:
                tags.add(k)
        except Exception:
            pass

    return sorted(tags)

def compute_virality_score(meta):
    # Simple weighted heuristic: motion + brevity + brightness (if available)
    motion = meta.get("motion_score", 0) / 100.0
    duration = meta.get("duration_seconds", 0)
    brevity = 1.0 if duration <= 30 else (0.8 if duration <= 90 else 0.5)
    score = (motion * 0.7 + brevity * 0.3) * 100.0
    return float(np.clip(score, 0.0, 100.0))

def process_video(path, languages=None, boost=False):
    # Extract thumbnail
    thumb = extract_thumbnail(path)
    # Motion analysis
    motion = analyze_motion(path)
    # Duration
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_seconds = total / (fps or 25.0) if total and fps else 0
    cap.release()
    meta = {
        "motion_score": motion["motion_score"],
        "duration_seconds": duration_seconds,
        "avg_energy": float(np.mean(motion["timeline"])) if motion["timeline"] else 0.0,
    }
    # Attempt optional AI transcription (graceful fallback)
    try:
        tr = ai.transcribe_audio(path)
        if tr and tr.get('text'):
            meta['transcript'] = tr.get('text')
            meta['transcript_lang'] = tr.get('language')
    except Exception:
        tr = None

    # Decide languages to generate tags for
    if languages and isinstance(languages, (list, tuple)) and languages:
        langs = languages
    else:
        # default to original transcript language or English
        langs = [meta.get('transcript_lang') or 'en']
    # allow boost flag
    if boost:
        meta['boost'] = True

    # Generate hashtags using AI multilang (falls back to heuristics)
    try:
        tags_multi = ai.generate_hashtags_multilang(meta.get('transcript',''), meta=meta, languages=langs, top_n=12, boost=boost)
    except Exception:
        tags_multi = {langs[0]: heuristic_hashtags(meta)}

    # Virality: prefer AI prediction if available
    ai_score = ai.predict_virality(meta=meta, text=meta.get('transcript',''))
    virality = ai_score if ai_score is not None else compute_virality_score(meta)
    return {
        "thumbnail": thumb.replace('\\\\', '/'),
        "hashtags": tags_multi,
        "virality_score": virality,
        "graph": motion["timeline"],
        "meta": meta,
    }

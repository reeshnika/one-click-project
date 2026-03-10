import os
import uuid
import json
from datetime import datetime
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Request, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Body

import aiofiles

import db

app = FastAPI(title="one click")


@app.on_event("startup")
def startup_check():
    import shutil, logging
    issues = []
    # Python runtime OK
    try:
        import sys
    except Exception as e:
        issues.append(f"python import error: {e}")
    # check cv2
    try:
        import cv2  # type: ignore
    except Exception as e:
        issues.append(f"opencv (cv2) not importable: {e}")
    # check ffmpeg binary
    if not shutil.which('ffmpeg'):
        issues.append('ffmpeg executable not found in PATH')
    # write status to processing.log for visibility
    try:
        with open(os.path.join('static','processing.log'), 'a', encoding='utf-8') as lf:
            lf.write(f"[{datetime.utcnow().isoformat()}] startup check issues: {issues}\n")
    except Exception:
        logging.warning('Could not write startup processing log')


@app.get('/health')
def health():
    import shutil
    out = {'python': True, 'opencv': False, 'ffmpeg': False}
    try:
        import cv2  # type: ignore
        out['opencv'] = True
    except Exception:
        out['opencv'] = False
    out['ffmpeg'] = bool(shutil.which('ffmpeg'))
    return JSONResponse(out)

templates = Jinja2Templates(directory="./static")
app.mount("/static", StaticFiles(directory="static"), name="static")

UPLOAD_DIR = os.path.join("static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
THUMB_DIR = os.path.join("static", "thumbnails")
os.makedirs(THUMB_DIR, exist_ok=True)

# initialize DB
db.init_db()

# Allow local frontend access during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/auth/register")
async def auth_register(request: Request):
    try:
        payload = await request.json()
    except Exception:
        form = await request.form()
        payload = dict(form)
    name = payload.get('name')
    email = payload.get('email')
    password = payload.get('password')
    if not (email and password and name):
        return JSONResponse({"error": "name, email and password required"}, status_code=400)
    # check existing
    try:
        existing = db.get_user_by_email(email)
        if existing:
            return JSONResponse({"error": "email already registered"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    try:
        uid = db.create_user(name=name, email=email, password=password)
        return JSONResponse({"id": uid, "status": "created"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/auth/login")
async def auth_login(request: Request):
    try:
        payload = await request.json()
    except Exception:
        form = await request.form()
        payload = dict(form)
    email = payload.get('email')
    password = payload.get('password')
    if not (email and password):
        return JSONResponse({"error": "email and password required"}, status_code=400)
    try:
        user = db.authenticate_user(email, password)
        if not user:
            return JSONResponse({"error": "invalid credentials"}, status_code=401)
        return JSONResponse({"status": "ok", "user": user})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


def _parse_langs(langs: Optional[str]) -> Optional[List[str]]:
    if not langs:
        return None
    return [l.strip() for l in langs.split(",") if l.strip()]


async def _save_file_async(upload: UploadFile, dest_path: str):
    # write in chunks to avoid large memory spikes
    async with aiofiles.open(dest_path, "wb") as out_f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            await out_f.write(chunk)


def _to_thumbnail_url(path: str) -> str:
    rel = os.path.relpath(path, start="static").replace('\\', '/')
    return f"/static/{rel}"


def _process_and_save(path: str, filename: str, kind: str, languages: Optional[List[str]], boost: bool, rec_id: str):
    try:
        # import lazily to keep startup light
        if kind == 'image':
            from processor import process_image
            result = process_image(path)
        else:
            from processor import process_video
            result = process_video(path, languages=languages, boost=boost)

        # prepare record updates
        thumb_url = _to_thumbnail_url(result.get('thumbnail')) if result.get('thumbnail') else None
        updates = {
            'thumbnail': thumb_url,
            'hashtags': result.get('hashtags'),
            'virality_score': result.get('virality_score'),
            'graph': result.get('graph'),
            'meta': result.get('meta'),
            'status': 'done'
        }
        db.update_analysis(rec_id, updates)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        # store error in DB and append to log for debugging
        db.update_analysis(rec_id, {'status': 'failed', 'meta': {'error': str(e)}})
        try:
            with open(os.path.join('static','processing.log'), 'a', encoding='utf-8') as lf:
                lf.write(f"[{datetime.utcnow().isoformat()}] Error processing {filename} (id={rec_id}):\n")
                lf.write(tb + "\n")
        except Exception:
            pass


@app.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    boost: Optional[str] = Form(None),
    langs: Optional[str] = Form(None),
):
    # save quickly
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    out_path = os.path.join(UPLOAD_DIR, filename)
    try:
        await _save_file_async(file, out_path)
    except Exception as e:
        return JSONResponse({"error": f"Could not save upload: {e}"}, status_code=500)

    # determine kind
    content_type = (file.content_type or '').lower()
    if content_type.startswith('image') or filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.gif')):
        kind = 'image'
    else:
        kind = 'video'

    rec_id = uuid.uuid4().hex
    created_at = datetime.utcnow().isoformat()
    # create minimal DB record so frontend can poll
    rec = {
        'id': rec_id,
        'filename': filename,
        'thumbnail': None,
        'hashtags': [],
        'virality_score': None,
        'graph': [],
        'meta': {'boost': bool(boost)},
        'status': 'processing',
        'created_at': created_at,
    }
    try:
        db.create_analysis(rec)
    except Exception as e:
        return JSONResponse({"error": f"DB error: {e}"}, status_code=500)

    # log upload arrival
    try:
        with open(os.path.join('static','processing.log'), 'a', encoding='utf-8') as lf:
            lf.write(f"[{datetime.utcnow().isoformat()}] upload received: {filename} kind={kind} id={rec_id}\n")
    except Exception:
        pass

    # If the upload is an image, process synchronously (fast) so user gets immediate thumbnail and tags
    if kind == 'image':
        try:
            from processor import process_image
            result = process_image(out_path)
            thumb_url = _to_thumbnail_url(result.get('thumbnail')) if result.get('thumbnail') else None
            updates = {
                'thumbnail': thumb_url,
                'hashtags': result.get('hashtags'),
                'virality_score': result.get('virality_score'),
                'graph': result.get('graph'),
                'meta': result.get('meta'),
                'status': 'done'
            }
            db.update_analysis(rec_id, updates)
            result_out = {
                'id': rec_id,
                'status': 'done',
                'thumbnail_url': thumb_url,
                'hashtags': result.get('hashtags'),
                'virality_score': result.get('virality_score'),
                'graph': result.get('graph'),
                'meta': result.get('meta')
            }
            return JSONResponse(result_out)
        except Exception as e:
            db.update_analysis(rec_id, {'status': 'failed', 'meta': {'error': str(e)}})
            return JSONResponse({"error": f"Processing error: {e}"}, status_code=500)

    # schedule background processing to keep upload response fast for videos
    lang_list = _parse_langs(langs)
    background_tasks.add_task(_process_and_save, out_path, filename, kind, lang_list, bool(boost), rec_id)

    return JSONResponse({"id": rec_id, "status": "processing", "analysis_url": f"/analysis/{rec_id}"})


@app.get("/analysis/{aid}")
def get_analysis(aid: str):
    rec = db.get_analysis(aid)
    if not rec:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(rec)


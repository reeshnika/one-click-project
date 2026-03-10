import sqlite3
import os
import json
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), 'data.db')

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS analyses (
        id TEXT PRIMARY KEY,
        filename TEXT,
        thumbnail TEXT,
        hashtags TEXT,
        virality_score REAL,
        graph TEXT,
        meta TEXT,
        status TEXT,
        created_at TEXT
    )
    ''')
    conn.commit()
    # Ensure 'status' column exists for older DBs
    try:
        cur.execute("PRAGMA table_info('analyses')")
        cols = [row[1] for row in cur.fetchall()]
        if 'status' not in cols:
            cur.execute("ALTER TABLE analyses ADD COLUMN status TEXT")
            conn.commit()
    except Exception:
        # if anything goes wrong, ignore — table may be created freshly
        pass
    conn.close()

    # Ensure users table exists (simple creator accounts)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT,
        email TEXT UNIQUE,
        password_hash TEXT,
        salt TEXT,
        created_at TEXT
    )
    ''')
    conn.commit()
    conn.close()


def _gen_salt():
    import os, binascii
    return binascii.hexlify(os.urandom(16)).decode('ascii')


def _hash_password(password: str, salt: str) -> str:
    import hashlib, binascii
    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), 100_000)
    return binascii.hexlify(dk).decode('ascii')


def create_user(name: str, email: str, password: str):
    # returns user id on success, raises on failure
    conn = get_conn()
    cur = conn.cursor()
    salt = _gen_salt()
    pw_hash = _hash_password(password, salt)
    uid = os.urandom(12).hex()
    try:
        cur.execute('''INSERT INTO users (id, name, email, password_hash, salt, created_at) VALUES (?, ?, ?, ?, ?, ?)''', (
            uid, name, email, pw_hash, salt, datetime.utcnow().isoformat()
        ))
        conn.commit()
        return uid
    finally:
        conn.close()


def get_user_by_email(email: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('SELECT * FROM users WHERE email = ?', (email,))
    r = cur.fetchone()
    conn.close()
    if not r:
        return None
    return {
        'id': r['id'],
        'name': r['name'],
        'email': r['email'],
        'password_hash': r['password_hash'],
        'salt': r['salt'],
        'created_at': r['created_at']
    }


def authenticate_user(email: str, password: str):
    u = get_user_by_email(email)
    if not u:
        return None
    expected = _hash_password(password, u['salt'])
    if expected == u['password_hash']:
        return {'id': u['id'], 'name': u['name'], 'email': u['email']}
    return None

def save_analysis(rec):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('''
            INSERT INTO analyses (id, filename, thumbnail, hashtags, virality_score, graph, meta, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        rec.get('id'),
        rec.get('filename'),
        rec.get('thumbnail'),
        json.dumps(rec.get('hashtags') or []),
        rec.get('virality_score'),
        json.dumps(rec.get('graph') or []),
        json.dumps(rec.get('meta') or {}),
                rec.get('status') or 'done',
                rec.get('created_at') or datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()


def create_analysis(rec):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('''
      INSERT INTO analyses (id, filename, thumbnail, hashtags, virality_score, graph, meta, status, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        rec.get('id'),
        rec.get('filename'),
        rec.get('thumbnail'),
        json.dumps(rec.get('hashtags') or []),
        rec.get('virality_score'),
        json.dumps(rec.get('graph') or []),
        json.dumps(rec.get('meta') or {}),
        rec.get('status') or 'processing',
        rec.get('created_at') or datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()


def update_analysis(aid, updates: dict):
    if not updates:
        return
    conn = get_conn()
    cur = conn.cursor()
    sets = []
    params = []
    # allowed keys and how to transform
    for k, v in updates.items():
        if k in ('filename', 'thumbnail', 'virality_score', 'status', 'created_at'):
            sets.append(f"{k} = ?")
            params.append(v)
        elif k == 'hashtags':
            sets.append('hashtags = ?')
            params.append(json.dumps(v or []))
        elif k == 'graph':
            sets.append('graph = ?')
            params.append(json.dumps(v or []))
        elif k == 'meta':
            sets.append('meta = ?')
            params.append(json.dumps(v or {}))
    params.append(aid)
    sql = f"UPDATE analyses SET {', '.join(sets)} WHERE id = ?"
    cur.execute(sql, params)
    conn.commit()
    conn.close()

def list_analyses(limit=50):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?', (limit,))
    rows = cur.fetchall()
    conn.close()
    out = []
    for r in rows:
        out.append({
            'id': r['id'],
            'filename': r['filename'],
            'thumbnail': r['thumbnail'],
            'hashtags': json.loads(r['hashtags'] or '[]'),
            'virality_score': r['virality_score'],
            'graph': json.loads(r['graph'] or '[]'),
            'meta': json.loads(r['meta'] or '{}'),
            'status': r['status'],
            'created_at': r['created_at']
        })
    return out

def get_analysis(aid):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute('SELECT * FROM analyses WHERE id = ?', (aid,))
    r = cur.fetchone()
    conn.close()
    if not r:
        return None
    return {
        'id': r['id'],
        'filename': r['filename'],
        'thumbnail': r['thumbnail'],
        'hashtags': json.loads(r['hashtags'] or '[]'),
        'virality_score': r['virality_score'],
        'graph': json.loads(r['graph'] or '[]'),
        'meta': json.loads(r['meta'] or '{}'),
        'status': r['status'],
        'created_at': r['created_at']
    }

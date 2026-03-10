"""Optional AI helpers: speech-to-text (whisper), language detection, translation,
and simple keyword-based hashtag extraction. All features are optional and will
gracefully fall back if dependencies are not installed.
"""
import re
from collections import Counter

# small stopword list to filter obvious words
STOPWORDS = set(
    "a an the and or is are was were in on at to for of with that this it as by from be has have i you we they he she".split()
)

def _safe_import(name):
    try:
        return __import__(name)
    except Exception:
        return None

def transcribe_audio(video_path):
    """Try to transcribe audio from the given video file using whisper if available.
    Returns a dict: {text, language, error}
    """
    whisper = _safe_import('whisper')
    if not whisper:
        return {"text": "", "language": None, "error": "whisper not installed"}
    try:
        model = whisper.load_model('small')
        res = model.transcribe(video_path)
        return {"text": res.get('text','').strip(), "language": res.get('language'), "error": None}
    except Exception as e:
        return {"text": "", "language": None, "error": str(e)}


def detect_language(text):
    langdetect = _safe_import('langdetect')
    if not langdetect:
        return None
    try:
        return langdetect.detect(text)
    except Exception:
        return None


def translate_text(text, target='en'):
    """Try to translate text to `target` using googletrans if available; else return original."""
    googletrans = _safe_import('googletrans')
    if not googletrans:
        return text
    try:
        trans = googletrans.Translator()
        out = trans.translate(text, dest=target)
        return out.text
    except Exception:
        return text


def extract_keywords(text, top_n=6):
    """Very lightweight keyword extraction: count words after basic cleaning and stopword removal."""
    if not text:
        return []
    s = text.lower()
    s = re.sub(r"[^a-z0-9\s]", ' ', s)
    tokens = [t for t in s.split() if t and t not in STOPWORDS and len(t) > 2]
    if not tokens:
        return []
    counts = Counter(tokens)
    most = [w for w,_ in counts.most_common(top_n)]
    # convert to hashtags
    tags = [('#' + w) for w in most]
    return tags


def _try_openai_generate(prompt, max_tokens=60):
    openai = _safe_import('openai')
    if not openai:
        return None
    key = None
    try:
        import os
        key = os.environ.get('OPENAI_API_KEY')
    except Exception:
        key = None
    if not key:
        return None
    try:
        openai.api_key = key
        resp = openai.ChatCompletion.create(
            model='gpt-4o-mini',
            messages=[{"role":"user","content":prompt}],
            max_tokens=max_tokens,
            temperature=0.8,
        )
        text = resp.choices[0].message.content.strip()
        return text
    except Exception:
        return None


def generate_hashtags(text='', meta=None, top_n=10, boost=False):
    """Generate hashtag list using OpenAI if available, else heuristic fallback.

    - `text` is transcript or caption text
    - `meta` is optional dict with motion_score/duration/etc to influence results
    - `boost` if True biases for viral/timely tags
    """
    meta = meta or {}
    # Try OpenAI first (if API key present). Provide a compact prompt.
    prompt = (
        "Generate a JSON array of up to {n} concise hashtags for a social media post."
        " Prefer short single-token tags, include trending/viral-style tags, and adapt to the content below."
        " Output only a JSON array like [\"#tag1\", \"#tag2\"] without extra text.\n\n"
        "Content:\n" + (text or "")
    ).format(n=top_n)
    if boost:
        prompt += "\nAdditional instruction: bias tags to maximize shareability and curiosity (use words like 'viral','challenge','wow','trending' where sensible)."

    try:
        out = _try_openai_generate(prompt, max_tokens=120)
        if out:
            # try to parse JSON
            import json
            try:
                parsed = json.loads(out)
                if isinstance(parsed, list):
                    return parsed[:top_n]
            except Exception:
                # fallback to splitting lines
                tags = re.findall(r"#\w+", out)
                if tags:
                    return tags[:top_n]
    except Exception:
        pass

    # Fallback heuristic: keywords + augmentations
    base_tags = extract_keywords(text or meta.get('title','') or '', top_n=top_n)
    # Add motion or intensity based tags
    motion = meta.get('motion_score', 0)
    if motion and motion > 60 and '#viral' not in base_tags:
        base_tags.insert(0, '#viral')
    # Add boost tags
    if boost:
        extras = ['#trending', '#challenge', '#mustwatch', '#wow', '#fyp', '#viral']
    else:
        extras = ['#trending', '#fyp']
    # Merge while preserving order
    for e in extras:
        if e not in base_tags:
            base_tags.append(e)
        if len(base_tags) >= top_n:
            break
    return base_tags[:top_n]


def generate_hashtags_multilang(text='', meta=None, languages=None, top_n=10, boost=False):
    """Return a dict mapping language code -> list of hashtags.
    If OpenAI is available it will attempt to generate per-language lists; otherwise
    it will translate the text and apply heuristics.
    """
    meta = meta or {}
    languages = languages or []
    if not languages:
        return {'en': generate_hashtags(text, meta=meta, top_n=top_n, boost=boost)}
    out = {}
    for lang in languages:
        # if lang is same as detected or 'en', generate directly
        if lang == 'en':
            out[lang] = generate_hashtags(text, meta=meta, top_n=top_n, boost=boost)
            continue
        # try OpenAI with explicit language instruction
        prompt = (
            f"Generate a JSON array of up to {top_n} concise hashtags in {lang} for the content below."
            " Output only a JSON array.\n\nContent:\n" + (text or "")
        )
        try:
            gen = _try_openai_generate(prompt, max_tokens=120)
            if gen:
                import json
                try:
                    parsed = json.loads(gen)
                    if isinstance(parsed, list):
                        out[lang] = parsed[:top_n]
                        continue
                except Exception:
                    tags = re.findall(r"#\w+", gen)
                    if tags:
                        out[lang] = tags[:top_n]
                        continue
        except Exception:
            pass

        # fallback: translate text and run heuristics
        try:
            translated = translate_text(text, target=lang)
        except Exception:
            translated = text
        out[lang] = generate_hashtags(translated, meta=meta, top_n=top_n, boost=boost)
    return out


def predict_virality(meta=None, text=''):
    """Predict a virality score 0..100 using OpenAI if available; else return None.
    This function returns a float or None.
    """
    meta = meta or {}
    prompt = (
        "You are given metadata about a short video or image and a transcript. "
        "Provide a single numeric virality score from 0 to 100 estimating how likely the content is to go viral."
        " Return only the number.\n\nMetadata:\n"
    )
    try:
        import json
        prompt += json.dumps(meta) + "\n\nTranscript:\n" + (text or '')
        out = _try_openai_generate(prompt, max_tokens=10)
        if out:
            # extract number
            m = re.search(r"(\d{1,3}(?:\.\d+)?)", out)
            if m:
                val = float(m.group(1))
                return float(max(0.0, min(100.0, val)))
    except Exception:
        pass
    return None

# app.py
import os
import re
import logging
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import streamlit as st
from sentence_transformers import SentenceTransformer, util
from keybert import KeyBERT

# ---------------------------
# Logging & Config
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gh-resume-assistant")

st.set_page_config(page_title="GitHub → Resume Assistant (OpenRouter)", page_icon="🚀", layout="wide")

# ---------------------------
# Theme
# ---------------------------
LIGHT_CSS = """
:root{ --bg:#FFFFFF; --card:#F7F7F8; --text:#0B1724; --muted:#4B5563; --accent:#0b5fff; }
body, .stApp { background-color: var(--bg); color: var(--text); font-family: 'Segoe UI', Tahoma, sans-serif; }
.stSidebar { background-color: var(--card); }
"""
DARK_CSS = """
:root{ --bg:#0B1220; --card:#0F1724; --text:#E6EEF8; --muted:#98A2B3; --accent:#6EA8FE; }
body, .stApp { background-color: var(--bg); color: var(--text); font-family: 'Segoe UI', Tahoma, sans-serif; }
.stSidebar { background-color: #0B1220; }
"""

with st.sidebar:
    st.header("⚙️ Settings")
    theme_choice = st.radio("Theme", ["Light", "Dark"], index=0)
    github_token_input = st.text_input("GitHub Token (optional)", type="password")
    show_snippets = st.checkbox("Show file list", value=True)
    similarity_threshold = st.slider("Min similarity (cosine)", 0.0, 1.0, 0.12, 0.01)
    top_k = st.number_input("Top K repos to show", 1, 20, 5)
    max_fetch_files = st.number_input("Max files per repo", 1, 20, 4)
    max_workers = st.number_input("Fetcher workers", 1, 8, 3)
    show_summary = st.checkbox("Show functionality summary", value=True)

st.markdown(f"<style>{LIGHT_CSS if theme_choice=='Light' else DARK_CSS}</style>", unsafe_allow_html=True)

# ---------------------------
# GitHub Config
# ---------------------------
GITHUB_TOKEN = github_token_input.strip() or os.environ.get("GITHUB_TOKEN", "").strip()
HEADERS = {"User-Agent": "gh-resume-assistant/3.0"}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"token {GITHUB_TOKEN}"

# ---------------------------
# OpenRouter Config
# ---------------------------
OPENROUTER_API_KEY = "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"
OPENROUTER_MODEL = "openai/gpt-3.5-turbo"

def call_openrouter(prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": 500
    }
    try:
        resp = requests.post("https://openrouter.ai/api/v1/chat/completions", json=data, headers=headers)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        else:
            logger.warning(f"OpenRouter error {resp.status_code}: {resp.text}")
            return ""
    except Exception as e:
        logger.warning(f"OpenRouter request failed: {e}")
        return ""

# ---------------------------
# Models
# ---------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_kw_model():
    try:
        return KeyBERT()
    except Exception:
        return None

embedder = load_embedding_model()
kw_model = load_kw_model()

# ---------------------------
# GitHub Helpers
# ---------------------------
def safe_get(url: str, headers: Dict = None, timeout: int = 20):
    try:
        return requests.get(url, headers=headers, timeout=timeout)
    except requests.RequestException:
        return None

def fetch_repos(username: str) -> List[Dict]:
    url = f"https://api.github.com/users/{username}/repos?per_page=200"
    r = safe_get(url, headers=HEADERS)
    if not r or r.status_code != 200:
        return []
    return r.json()

def fetch_file_text(download_url: str, timeout: int = 15) -> str:
    r = safe_get(download_url, headers=HEADERS, timeout=timeout)
    return r.text if r and r.status_code == 200 else ""

def fetch_repo_files(repo_json: Dict, max_files: int = 4, per_file_limit: int = 3000) -> Dict:
    full_repo_name = repo_json.get("full_name", "")
    description = repo_json.get("description") or ""
    base = f"https://api.github.com/repos/{full_repo_name}/contents"
    stack, files_collected, texts = [""], [], []

    try:
        while stack and len(files_collected) < max_files:
            path = stack.pop()
            url = base + (f"/{path}" if path else "")
            r = safe_get(url, headers=HEADERS, timeout=15)
            if not r or r.status_code != 200:
                continue
            items = r.json()
            if isinstance(items, dict):
                items = [items]
            for it in items:
                if it.get("type") == "file":
                    name = it["name"].lower()
                    if any(name.endswith(ext) for ext in [".py",".js",".ts",".ipynb",".md",".txt"]):
                        files_collected.append(it["name"])
                        txt = fetch_file_text(it.get("download_url"))
                        if txt:
                            texts.append(txt[:per_file_limit])
                    if len(files_collected) >= max_files:
                        break
                elif it.get("type") == "dir":
                    stack.append(it.get("path"))
    except Exception:
        pass

    return {
        "name": full_repo_name.split("/")[-1],
        "full_name": full_repo_name,
        "files": files_collected,
        "description": description,
        "code_text": "\n\n".join(texts)
    }

def build_repo_docs(repos_json: List[Dict], max_workers: int = 3, max_files: int = 4) -> List[Dict]:
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_repo_files, r, max_files): r.get("full_name") for r in repos_json if r.get("full_name")}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception:
                continue
    return results

# ---------------------------
# Similarity
# ---------------------------
def compute_similarity(jd_text: str, repo_docs: List[Dict], embedder) -> List[float]:
    corpus = [jd_text.strip().lower()] + [
        (r.get("code_text","") + " " + r.get("description","")).lower() for r in repo_docs
    ]
    embeddings = embedder.encode(corpus, convert_to_tensor=True)
    return util.cos_sim(embeddings[0:1], embeddings[1:])[0].tolist()

# ---------------------------
# Summary + Bullet Generator (refined)
# ---------------------------
def generate_summary_and_bullets(name: str, code_text: str, description: str, jd_text: str) -> (str, List[str]):
    prompt = f"""
You are an expert resume writer and software analyst.

TASKS:
1. Write a concise SUMMARY (2–3 plain-English sentences) that explains:
   - The project purpose
   - Main features or functionality
   - Key technologies used
   - Outcomes or benefits

2. Generate exactly 3 BULLETS:
   - Each bullet must start with a strong, varied action verb (Implemented, Designed, Optimized, Engineered, Automated, Built, etc.)
   - Do not repeat the same verb across all bullets
   - Include at least one technology per bullet
   - Use clean phrasing (avoid "Developed implement..." → just "Implemented...")
   - Use metrics (dataset size, accuracy, performance) if present, otherwise just describe outcomes
   - Keep each bullet under ~25 words

Repository: {name}
Description: {description}
Code: {code_text[:1500]}
Job Description: {jd_text}

FORMAT:
SUMMARY:
(2–3 sentences)

BULLETS:
- Bullet 1
- Bullet 2
- Bullet 3
    """

    output = call_openrouter(prompt)
    if not output:
        return description or "This project implements key functionality.", [
            f"Implemented {name} using relevant technologies to deliver project outcomes.",
            f"Designed and integrated features in {name}, improving usability and efficiency.",
            f"Optimized workflows in {name}, increasing reliability and scalability."
        ]

    summary = ""
    bullets = []
    for line in output.splitlines():
        line = line.strip()
        if line.lower().startswith("summary:"):
            summary = line.split(":",1)[1].strip()
        elif line.startswith("- "):
            bullets.append(line[2:].strip())

    if not summary:
        summary = description or "This project implements key functionality."
    if len(bullets) < 3:
        bullets.extend([
            f"Implemented {name} using relevant technologies to deliver project outcomes.",
            f"Designed and integrated features in {name}, improving usability and efficiency.",
            f"Optimized workflows in {name}, increasing reliability and scalability."
        ])
        bullets = bullets[:3]

    # Cleanup: remove awkward phrases and enforce verb variation
    verbs = ["Implemented","Designed","Optimized","Engineered","Automated","Built","Refactored","Improved"]
    cleaned = []
    used_verbs = set()

    for i, b in enumerate(bullets):
        b = re.sub(r"Developed\s+(implement|analyze|design|build)", r"\1ed", b, flags=re.I)
        b = re.sub(r"\s+", " ", b).strip()
        if not any(b.lower().startswith(v.lower()) for v in verbs):
            verb = verbs[i % len(verbs)]
            b = f"{verb} {b[0].lower() + b[1:]}" if b else b
        else:
            # rotate verbs to avoid repetition
            verb = next((v for v in verbs if not b.lower().startswith(v.lower()) and v not in used_verbs), None)
            if verb:
                b = re.sub(r"^\w+", verb, b)
        used_verbs.add(b.split()[0])
        cleaned.append(b)

    return summary, cleaned[:3]

# ---------------------------
# UI Layout
# ---------------------------
st.title("🚀 GitHub → Resume Assistant (OpenRouter)")
st.markdown("Paste a Job Description and your GitHub username — the app will generate recruiter-grade bullets dynamically using OpenRouter.")

username = st.text_input("GitHub username", placeholder="your-github-username")
jd_text = st.text_area("Paste the Job Description (JD) here", height=260)
fetch_button = st.button("Suggest Projects")

if fetch_button:
    if not username or not jd_text:
        st.error("Provide both GitHub username and JD.")
        st.stop()

    with st.spinner("Fetching repos..."):
        repos_json = fetch_repos(username)
        if not repos_json:
            st.error("No repositories found.")
            st.stop()

    with st.spinner("Fetching repo files..."):
        repo_docs = build_repo_docs(repos_json, int(max_workers), int(max_fetch_files))
    repo_docs = [r for r in repo_docs if r.get("code_text") or r.get("description")]
    if not repo_docs:
        st.warning("No usable code or description found.")
        st.stop()

    with st.spinner("Computing similarities..."):
        sims = compute_similarity(jd_text, repo_docs, embedder)
    scored = sorted(zip(repo_docs, sims), key=lambda x: x[1], reverse=True)[:int(top_k)]

    st.success(f"✅ Found {len(scored)} relevant repositories.")
    for meta, score in scored:
        st.markdown(f"### 📂 {meta['name']} — Score: {score:.3f}")
        if meta.get("files") and show_snippets:
            st.write("**Files:** " + ", ".join(meta.get("files", [])[:6]))
        with st.spinner(f"Generating bullets for {meta['name']}..."):
            summary, bullets = generate_summary_and_bullets(meta['name'], meta.get("code_text",""), meta.get("description",""), jd_text)
        if show_summary and summary:
            st.write("**Summary:** " + summary)
        for b in bullets:
            st.markdown(f"- {b}")
        st.download_button(f"⬇️ Download bullets ({meta['name']})", "\n".join([f"- {x}" for x in bullets]), file_name=f"{meta['name']}_bullets.txt")

st.markdown("---")
st.caption("⚡ Powered by Sentence-BERT + OpenRouter • ATS-optimized, code-aware resume bullets")

import warnings
warnings.filterwarnings('ignore', message='.*torch.classes.*')
warnings.filterwarnings('ignore', message='.*resume_download.*')
import os
import base64
import time
import streamlit as st
import guru_db
import guru_text
import requests
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError



# ---------------------------
# Settings
# ---------------------------
st.set_page_config(
    page_title="BoardGame Guru",
    page_icon="assets/images/guru_logo.png",  
    layout="centered"
)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"





# ---------------------------
# Custom CSS for styling
# ---------------------------
st.markdown(
    """
    <style>
    /* Sidebar background */
    section[data-testid="stSidebar"] { background-color: #2D1940; color: #FFB703; }

    /* Board Game Name input */
    div[data-testid="stTextInput"] > div > input { 
        background-color: #3F00DE !important; 
        color: white !important; 
    }


 /* Reduce spacing for all headers and paragraphs in sidebar */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] p {
        margin-top: 2px !important;
        margin-bottom: 2px !important;
    }

    /* Reduce spacing above/below all Streamlit buttons in sidebar */
    section[data-testid="stSidebar"] div.stButton > button {
        margin-top: 4px !important;
        margin-bottom: 2px !important;
    }

    /* Optional: reduce spacing for markdown separators */
    section[data-testid="stSidebar"] hr {
        margin-top: 4px !important;
        margin-bottom: 8px !important;
    }

    
    
    /* 1. Target the actual <textarea> element (background and live text color) */
    textarea {
        background-color: #531DB3 !important; 
        color: white !important; 
    }

    /* 2. Target the placeholder text color inside the <textarea> */
    textarea::placeholder {
        color: #9F8DB0 !important; /* Bright color for visibility */
        opacity: 0.8 !important;      /* Ensure full opacity */
    }

    
    /* Drag & drop uploader */
    div[data-testid="stFileUploader"] > section {
        background-color: #E3B646 !important;
        border: 3px dashed black !important;
        border-radius: 15px !important;
        color: black !important;
        padding: 50px !important;
        min-height: 140px !important;
        font-size: 18px !important;
        text-align: center !important;
    }
    div[data-testid="stFileUploader"] > section * { color: black !important; font-weight: bold !important; }
    div[data-testid="stFileUploader"] section button {
        background-color: #08010D !important; color: #E3B646 !important;
        border: 2px solid #E3B646 !important; border-radius: 8px !important;
        padding: 8px 16px !important; font-weight: bold !important; font-size: 16px !important; cursor: pointer !important;
    }
    div[data-testid="stFileUploader"] section button:hover { background-color: #000000 !important; color: #FAFAFA !important; }

    .stAlert.stAlert-info { background-color: #2C2C3C !important; color: #FAFAFA !important; border: 1px solid #FFB703 !important; }

    /* Reset Chat button (sidebar) */
    section[data-testid="stSidebar"] div.stButton > button {
        background-color: #D13B3B !important; color: #FAFAFA !important;
        border-radius: 8px !important; border: 2px solid #8B0000 !important;
        font-weight: bold !important; font-size: 16px !important; width: 160px !important; height: 42px !important;
        margin-top: 10px !important; transition: all 0.2s ease-in-out !important;
    }
    section[data-testid="stSidebar"] div.stButton > button:hover { background-color: #DE0202 !important; color: white !important; transform: scale(1.05); }

    button[title="Close sidebar"], button[title="Open sidebar"] { background-color: transparent !important; border: none !important; color: inherit !important; }

    /* Process PDFs button (main) */
    div[data-testid="stButton"] > button {
        background-color: #569958 !important; color: white !important; 
        border-radius: 8px !important; height: 42px !important; width: 160px !important;
        font-weight: bold !important; font-size: 16px !important; border: 2px solid #2E7D32 !important;
        transition: all 0.2s ease-in-out !important;
    }
    div[data-testid="stButton"] > button:hover { background-color: #027300 !important; transform: scale(1.05); }

    /* Sticky game name */
    .sticky-game-name { position: sticky; top: 0; background-color:#08010D; color:#FFB703; padding:5px; z-index:1000; font-size: 40px; font-weight: bold; }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------
# Session state defaults
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_uploaded_files" not in st.session_state:
    st.session_state.last_uploaded_files = []

if "game_name" not in st.session_state:
    st.session_state.game_name = ""

if "file_uploader_key" not in st.session_state:
    st.session_state.file_uploader_key = 0  # used to reset uploader

if "pdfs_processed" not in st.session_state:
    st.session_state.pdfs_processed = False

if "processing_pdfs" not in st.session_state:
    st.session_state.processing_pdfs = False

if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "Groq"

# ---------------------------
# LLM provider setup
# ---------------------------
groq_cfg = st.secrets.get("groq", {})
openai_cfg = st.secrets.get("openai", {})
gemini_cfg = st.secrets.get("gemini", {})

GROQ_API_KEY = groq_cfg.get("api_key") or os.getenv("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/responses"
GROQ_MODEL = groq_cfg.get("model") or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

OPENAI_API_KEY = openai_cfg.get("api_key") or os.getenv("OPENAI_API_KEY", "")
OPENAI_API_URL = "https://api.openai.com/v1/responses"
OPENAI_MODEL = openai_cfg.get("model") or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

GEMINI_API_KEY = gemini_cfg.get("api_key") or os.getenv("GEMINI_API_KEY", "")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
GEMINI_MODEL = gemini_cfg.get("model") or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

AVAILABLE_PROVIDERS = []
if GROQ_API_KEY:
    AVAILABLE_PROVIDERS.append("Groq")
if OPENAI_API_KEY:
    AVAILABLE_PROVIDERS.append("OpenAI")
if GEMINI_API_KEY:
    AVAILABLE_PROVIDERS.append("Gemini")

if not AVAILABLE_PROVIDERS:
    AVAILABLE_PROVIDERS = ["Groq"]

if st.session_state.llm_provider not in AVAILABLE_PROVIDERS:
    st.session_state.llm_provider = AVAILABLE_PROVIDERS[0]

# ---------------------------
# App header
# ---------------------------
col1, col2 = st.columns([6, 23])
with col1:
    st.image("assets/images/guru_logo.png", width=120)
with col2:
    st.markdown("<h1 style='color:#FAFAFA; margin-top: 15px;'>BoardGame Guru</h1>", unsafe_allow_html=True)

st.write("Upload board game rulebooks in PDF format and ask questions about the rules!")
st.caption("📘 English only: please upload English rulebooks and ask your questions in English.")


# ---------------------------
# Game Name Input
# ---------------------------
game_name_input = st.text_input(
    "Board Game Name:",
    value=st.session_state.game_name,
    key=f"game_name_input_{st.session_state.file_uploader_key}"
)
if game_name_input:
    st.session_state.game_name = game_name_input




# ---------------------------
# Sidebar: Reset button & Game Name display
# ---------------------------
with st.sidebar:
    if st.session_state.game_name:
        st.markdown(f"<h3 style='color:#FFB703; font-size:20px; margin-bottom: 2px !important; font-family:Comic Sans MS;'>{st.session_state.game_name}</h3>", 
                    unsafe_allow_html=True)
    st.markdown("---")
    st.selectbox("Model Provider", AVAILABLE_PROVIDERS, key="llm_provider")
    if len(AVAILABLE_PROVIDERS) == 1:
        st.caption(f"Only {AVAILABLE_PROVIDERS[0]} is configured in this deployment.")
    if st.button("🧹 Reset Chat", key="reset"):
        st.session_state.messages = []
        st.session_state.last_uploaded_files = []
        st.session_state.game_name = ""
        st.session_state.file_uploader_key += 1
        st.session_state.pdfs_processed = False
        st.session_state.processing_pdfs = False
        st.session_state.pop("index", None)
        st.session_state.pop("all_chunks", None)
        st.session_state.pop("pdf_messages", None)
        st.session_state.pop("pdf_warnings", None)
        # Caches are shared by every user of the app, so they are not cleared here.
        st.rerun()

# ---------------------------
# Sidebar: Buy Me a Coffee
# ---------------------------

with st.sidebar:
    # Separator
    st.markdown("---")
    
    # Styled text
    st.markdown(
        """
        <p style="color:#FCF2D9; font-size:16px;">
        💰 Support me!<br>
        Your support helps me maintain and improve the app.
        </p>
        """,
        unsafe_allow_html=True
    )

    # Styled button with hover effect
    st.markdown(
        """
        <style>
        .bmc-button {
            background-color:#3679AD;
            color:white;
            border:none;
            border-radius:8px;
            padding:10px 20px;
            font-size:16px;
            font-weight:bold;
            cursor:pointer;
            margin-top:5px;
            margin-bottom:18px;
            transition: all 0.3s ease;
        }
        .bmc-button:hover {
            background-color:#003AAB;
            transform: scale(1.05);
        }
        </style>
        <a href="https://buymeacoffee.com/vasileios" target="_blank">
            <button class="bmc-button">☕ Buy Me a Coffee</button>
        </a>
        """,
        unsafe_allow_html=True
    )




# -------------------------
# Sidebar: Promo cards for your other apps
# -------------------------
with st.sidebar:
    _app_dir = os.path.dirname(os.path.abspath(__file__))
    scout_logo_path = os.path.join(_app_dir, "assets", "images", "scout_logo.png")
    broke_logo_path = os.path.join(_app_dir, "assets", "images", "broke_logo.png")


    def render_sidebar_promo_card(image_path, target_url, title, description, width=48):
        image_html = ""
        if os.path.exists(image_path):
            with open(image_path, "rb") as img_file:
                encoded_image = base64.b64encode(img_file.read()).decode()
            image_html = f'<img src="data:image/png;base64,{encoded_image}" alt="{title}" style="width:{width}px; height:auto; display:block; border-radius:8px; flex-shrink:0;">'

        st.markdown(
            f'''
            <a href="{target_url}" target="_blank" rel="noopener noreferrer"
               style="display:block; text-decoration:none; cursor:pointer;
                      background-color:#021421; border:1px solid #6A2B96;
                      border-radius:10px; padding:10px 12px; margin:2px 0 12px 0;">
                <span style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">
                    {image_html}
                    <span style="color:#FCF2D9; font-size:15px; font-weight:700;">{title}</span>
                </span>
                <span style="display:block; color:#E6D8F0; font-size:12px; margin:0; line-height:1.4;">{description}</span>
            </a>
            ''',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown('<p style="color:#FCF2D9; font-size:14px; font-weight:600; margin:0 0 4px 0;">🎮 Check my other apps!</p>', unsafe_allow_html=True)
    render_sidebar_promo_card(
        scout_logo_path,
        "https://boardgame-scout.streamlit.app/",
        "BoardGame Scout",
        "Discover games and get recommendations through the entire BGG database.",
    )

    render_sidebar_promo_card(
        broke_logo_path,
        "https://boardgame-broke.streamlit.app/",
        "BoardGame Broke",
        "Compare Greek store prices and availability for board games.",
    )


# ---------------------------
# Sidebar: Daily token usage
# ---------------------------
DATABASE_URL = st.secrets.get("neon", {}).get("url") or os.getenv("NEON_URL", "")
MAX_TOKENS_PER_DAY = 200_000  # Groq free-tier limit


@st.cache_data(ttl=60, show_spinner=False)
def load_daily_tokens():
    """Groq tokens used today (UTC), or None if the database can't be reached."""
    if not DATABASE_URL:
        return None
    try:
        return guru_db.get_daily_tokens(DATABASE_URL, "Groq")
    except Exception as e:
        print(f"Could not read token usage: {type(e).__name__}")
        return None


def record_daily_tokens(tokens):
    """Add one Groq request's tokens to today's total in the database."""
    if not DATABASE_URL:
        return
    try:
        guru_db.add_daily_tokens(DATABASE_URL, "Groq", tokens)
        load_daily_tokens.clear()
    except Exception as e:
        print(f"Could not record token usage: {type(e).__name__}")


with st.sidebar:
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown("### 📊 Daily Token Usage")

    current_tokens = load_daily_tokens()
    if current_tokens is None:
        st.caption("Usage counter is unavailable right now.")
    else:
        used_percentage = min(current_tokens / MAX_TOKENS_PER_DAY, 1.0)
        st.progress(used_percentage, text=f"{used_percentage*100:.1f}%")

    # Note about reset time: the counter resets at midnight UTC, which is 02:00 in Greek
    # winter time (UTC+2) and 03:00 in Greek summer time (UTC+3).
    try:
        next_reset_utc = datetime.combine(
            datetime.now(timezone.utc).date() + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc
        )
        reset_local = next_reset_utc.astimezone(ZoneInfo("Europe/Athens")).strftime("%H:%M")
        reset_note = f"ℹ️ Token usage resets every day at 00:00 UTC ({reset_local} Greek time)"
    except ZoneInfoNotFoundError:
        reset_note = "ℹ️ Token usage resets every day at 00:00 UTC"
    st.markdown(f"<p style='color:#FCF2D9; font-size:14px;'>{reset_note}</p>", unsafe_allow_html=True)



REQUEST_TIMEOUT = 90  # seconds
HISTORY_TURNS = 2  # previous question/answer pairs sent along for follow-up questions
TOP_K = 10  # rulebook chunks sent to the model per question


def _sse_events(response):
    """Yield parsed JSON payloads from a server-sent-events (streaming) response."""
    for raw_line in response.iter_lines():
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


def _http_error_message(provider, response):
    code = response.status_code
    if code == 429:
        if provider == "Groq":
            return (
                "⚠️ The model usage limit has been reached. "
                "Please try again in a few minutes. If the day limit has been reached, try again tomorrow."
            )
        return f"⚠️ {provider} rate limit reached. Please try again shortly."
    if code in (400, 413):
        return (
            f"⚠️ {provider} could not process this request, usually because it is too large. "
            "Try a shorter question or process fewer PDFs."
        )
    return f"❌ API Error ({code}): {response.text[:500]}"


def _record_groq_usage(usage):
    """Add the tokens one Groq response used to the daily counter."""
    if not usage:
        return
    used = usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0))
    if used:
        record_daily_tokens(int(used))


def _stream_responses_api(provider, url, api_key, model, prompt, max_tokens, temperature, track_usage=False):
    """Stream text from an OpenAI-style Responses API (used by both Groq and OpenAI)."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    try:
        with requests.post(url, headers=headers, json=payload, stream=True, timeout=REQUEST_TIMEOUT) as response:
            if response.status_code != 200:
                yield _http_error_message(provider, response)
                return

            got_text = False
            for event in _sse_events(response):
                event_type = event.get("type", "")
                if event_type == "response.output_text.delta":
                    delta = event.get("delta")
                    if delta:
                        got_text = True
                        yield delta
                elif event_type in ("response.completed", "response.incomplete"):
                    if track_usage:
                        _record_groq_usage(event.get("response", {}).get("usage"))
                elif event_type in ("error", "response.failed"):
                    if not got_text:
                        yield f"⚠️ {provider} reported an error while answering. Please try again."
                    return

            if not got_text:
                yield f"⚠️ Unexpected response format from {provider}. Please try again."

    except requests.exceptions.RequestException as e:
        yield f"❌ Network error while contacting {provider} ({type(e).__name__}). Please try again."


def groq_stream(prompt, max_tokens=250, temperature=0):
    if not GROQ_API_KEY:
        yield "❌ Groq API key is missing. Add groq.api_key in Streamlit secrets or set GROQ_API_KEY."
        return
    yield from _stream_responses_api(
        "Groq", GROQ_API_URL, GROQ_API_KEY, GROQ_MODEL, prompt, max_tokens, temperature, track_usage=True
    )


def openai_stream(prompt, max_tokens=250, temperature=0):
    if not OPENAI_API_KEY:
        yield "❌ OpenAI API key is missing. Add openai.api_key in Streamlit secrets or set OPENAI_API_KEY."
        return
    yield from _stream_responses_api(
        "OpenAI", OPENAI_API_URL, OPENAI_API_KEY, OPENAI_MODEL, prompt, max_tokens, temperature
    )


def gemini_stream(prompt, max_tokens=250, temperature=0):
    if not GEMINI_API_KEY:
        yield "❌ Gemini API key is missing. Add gemini.api_key in Streamlit secrets or set GEMINI_API_KEY."
        return

    # The key goes in a header, not the URL, so it can never appear in an error message.
    url = f"{GEMINI_API_URL}{GEMINI_MODEL}:streamGenerateContent?alt=sse"
    headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    try:
        with requests.post(url, headers=headers, json=payload, stream=True, timeout=REQUEST_TIMEOUT) as response:
            if response.status_code != 200:
                yield _http_error_message("Gemini", response)
                return

            got_text = False
            for event in _sse_events(response):
                for candidate in event.get("candidates", []):
                    for part in candidate.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            got_text = True
                            yield part["text"]

            if not got_text:
                yield "⚠️ Unexpected response format from Gemini. Please try again."

    except requests.exceptions.RequestException as e:
        yield f"❌ Network error while contacting Gemini ({type(e).__name__}). Please try again."


def llm_stream(prompt, max_tokens=250, temperature=0):
    if st.session_state.llm_provider == "OpenAI":
        return openai_stream(prompt, max_tokens=max_tokens, temperature=temperature)
    if st.session_state.llm_provider == "Gemini":
        return gemini_stream(prompt, max_tokens=max_tokens, temperature=temperature)
    return groq_stream(prompt, max_tokens=max_tokens, temperature=temperature)


def _is_error_message(text):
    return text.startswith(("⚠️", "❌"))


def _recent_history(history):
    """Format the last few question/answer pairs so follow-up questions keep their context."""
    lines = []
    for msg in history[-2 * HISTORY_TURNS:]:
        content = msg["content"]
        if msg["role"] == "assistant" and _is_error_message(content):
            continue
        if len(content) > 600:
            content = content[:600] + "…"
        speaker = "User" if msg["role"] == "user" else "Guru"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def _retrieve_chunks(query, history):
    """Find the most relevant chunks for the question.

    Most come from the question alone; the rest come from the question combined with the
    previous one, so a follow-up like "and with 2 players?" still finds the right section.
    """
    model = load_embedding_model()
    index = st.session_state.index
    k = min(TOP_K, index.ntotal)

    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    _, idxs = index.search(query_vec, k)
    ordered = list(idxs[0])

    previous_questions = [m["content"] for m in history if m["role"] == "user"]
    if previous_questions:
        ordered = ordered[: max(k - 3, 1)]
        combined = f"{previous_questions[-1]}\n{query}"
        combined_vec = model.encode([combined], convert_to_numpy=True, normalize_embeddings=True)
        _, combined_idxs = index.search(combined_vec, k)
        for i in combined_idxs[0]:
            if len(ordered) >= k:
                break
            if i not in ordered:
                ordered.append(i)

    return [st.session_state.all_chunks[i] for i in ordered if i >= 0]


def _format_excerpts(chunks):
    """Label each excerpt with its document and pages so the model can cite them."""
    return "\n\n".join(
        f"[{chunk['source']}, {guru_text.page_label(chunk)}]\n{chunk['text'].strip()}" for chunk in chunks
    )


def _rag_stream(query, history):
    """Run RAG retrieval and stream an answer from the selected provider."""
    retrieved_text = _format_excerpts(_retrieve_chunks(query, history))

    conversation = _recent_history(history)
    conversation_block = (
        f"\nRecent conversation (use it only to understand what the question refers to):\n{conversation}\n"
        if conversation else ""
    )

    prompt = f"""
You are a board game rules expert.

Here are the most relevant excerpts from the rulebook. Each starts with [document, page]:

{retrieved_text}
{conversation_block}
Question: {query}

Answer clearly and concisely, based only on the rulebook excerpts.
Cite the page each rule comes from, like (p. 12). If the excerpts come from more than one
document, include the document name too, like (FAQ.pdf, p. 3).
If the answer isn't found, say: "That information is not found in the rulebook."
"""
    return llm_stream(prompt, max_tokens=3000, temperature=0.3)


@st.fragment
def chat_ui():
    """Renders chat history and generates answer as a fragment — no full-page flash."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Generate only when the last message is from the user
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        question = st.session_state.messages[-1]["content"]
        history = st.session_state.messages[:-1]
        with st.chat_message("assistant"):
            with st.spinner("Meditating..."):
                stream = _rag_stream(question, history)
                first_piece = next(stream, "")
            answer = _show_streamed_answer(first_piece, stream)
        st.session_state.messages.append({"role": "assistant", "content": answer})


def _show_streamed_answer(first_piece, stream):
    """Show the answer as it arrives and return the full text.

    Not st.write_stream: that function imports pyarrow, which fails to load on Streamlit Cloud.
    """
    placeholder = st.empty()
    answer = first_piece
    last_update = 0.0
    for piece in stream:
        answer += piece
        now = time.monotonic()
        if now - last_update > 0.05:  # redraw at most ~20 times a second
            placeholder.markdown(answer + " ▌")
            last_update = now
    placeholder.markdown(answer)
    return answer


@st.cache_data(show_spinner=False, max_entries=20, ttl=6 * 3600)
def extract_pdf_pages(file_data):
    """Return (file name, list of page texts) for each PDF."""
    return [(file_name, guru_text.extract_pages(content)) for file_name, content in file_data]


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """Load the embedding model once per server, shared by all users."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_data(show_spinner=False, max_entries=20, ttl=6 * 3600)
def embed_chunks(chunks):
    """Embed a tuple of chunks. Vectors are normalised so inner product = cosine similarity."""
    model = load_embedding_model()
    embeddings = model.encode(
        list(chunks), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    return embeddings.astype("float32")


def build_faiss_index(embeddings):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index





# ---------------------------
# File uploader
# ---------------------------
uploaded_files = st.file_uploader(
    "Upload one or more rulebook PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"file_uploader_{st.session_state.file_uploader_key}"
)
if not uploaded_files:
    st.info("Please upload one or more PDF rulebooks to continue.")
    st.stop()

st.caption(f"Selected files: {len(uploaded_files)}")

# ---------------------------
# Process PDFs button
# ---------------------------
if st.button("⚙️ Process PDFs", disabled=st.session_state.processing_pdfs):
    current_files = [f.name for f in uploaded_files]
    if current_files != st.session_state.last_uploaded_files:
        st.session_state.messages = []
        st.session_state.last_uploaded_files = current_files

    st.session_state.processing_pdfs = True

    status_box = st.status("Processing PDFs...", expanded=True)
    try:
        status_box.write("Reading and extracting text from uploaded PDFs...")
        file_data = tuple((f.name, f.getvalue()) for f in uploaded_files)
        pdf_pages = extract_pdf_pages(file_data)

        status_box.write("Splitting rulebook content into retrievable chunks...")
        all_chunks = []
        readable_files = 0
        pdf_warnings = []
        for name, pages in pdf_pages:
            # Scanned rulebooks are images of pages: pypdf finds (almost) no text in them.
            if guru_text.is_scanned(pages):
                pdf_warnings.append(
                    f"⚠️ '{name}' contains no readable text (it is probably a scanned image) and was skipped."
                )
                continue
            readable_files += 1
            all_chunks.extend({**chunk, "source": name} for chunk in guru_text.chunk_pages(pages))

        if not all_chunks:
            raise ValueError(
                "None of the uploaded PDFs contain readable text. "
                "Scanned rulebooks are not supported yet: please upload a PDF with selectable text."
            )

        status_box.write("Building embeddings and search index...")
        embeddings = embed_chunks(tuple(chunk["text"] for chunk in all_chunks))
        st.session_state.index = build_faiss_index(embeddings)
        st.session_state.all_chunks = all_chunks
        st.session_state.pdfs_processed = True

        # ✅ Store messages only (don't display yet)
        st.session_state.pdf_warnings = pdf_warnings
        st.session_state.pdf_messages = [
            f"✅ Loaded {readable_files} PDF(s) successfully",
            f"✅ Indexed {len(all_chunks)} text chunks for retrieval"
        ]

        status_box.update(label="PDF processing complete", state="complete", expanded=False)
    except Exception as e:
        st.session_state.pdfs_processed = False
        status_box.update(label="PDF processing failed", state="error", expanded=True)
        st.error(f"Failed while processing PDFs: {e}")
    finally:
        st.session_state.processing_pdfs = False


# ---------------------------
# Stop until PDFs are processed
# ---------------------------
if not st.session_state.get("pdfs_processed", False):
    st.stop()

# Redisplay success messages after re-run
if "pdf_messages" in st.session_state:
    for msg in st.session_state.pdf_messages:
        st.success(msg)
for msg in st.session_state.get("pdf_warnings", []):
    st.warning(msg)



# ---------------------------
# Visual separator before chat section
# ---------------------------
st.markdown("<hr style='border:2px solid cyan; margin-top:30px; margin-bottom:30px;'>", unsafe_allow_html=True)
st.markdown("<h3 style='color:#00FFFF;'>💬 Chat with the Guru</h3>", unsafe_allow_html=True)
st.caption(f"Active provider: {st.session_state.llm_provider}")

# Chat input at the main script level so Streamlit keeps it sticky at the bottom.
query = st.chat_input("Ask a question about the rules:")
if query:
    st.session_state.messages.append({"role": "user", "content": query})

chat_ui()

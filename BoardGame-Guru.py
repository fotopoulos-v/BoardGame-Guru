import warnings
warnings.filterwarnings('ignore', message='.*torch.classes.*')
warnings.filterwarnings('ignore', message='.*resume_download.*')
import os
import base64
import io
import re
import time
import streamlit as st
import guru_activity
import guru_cache
import guru_db
import guru_library
import guru_removals
import guru_submissions
import guru_telegram
import guru_text
import guru_voice
from difflib import SequenceMatcher
from html import escape
from PIL import Image
import requests
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo



# ---------------------------
# Settings
# ---------------------------
st.set_page_config(
    page_title="BoardGame Guru",
    page_icon="assets/images/guru_logo.png",  
    layout="centered"
)
DATABASE_URL = st.secrets.get("neon", {}).get("url") or os.getenv("NEON_URL", "")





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

    /* Open drop-down lists: a framed box that stands out from the page */
    div[data-baseweb="popover"]:has([data-testid="stSelectboxVirtualDropdown"]) { background: transparent !important; }
    div[data-baseweb="popover"]:has([data-testid="stSelectboxVirtualDropdown"]) > div {
        margin: 6px 0; border: 1px solid #FFB703; border-radius: 10px; overflow: hidden;
        background-color: #1B0B2B !important; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6);
    }
    ul[data-testid="stSelectboxVirtualDropdown"] { background-color: #1B0B2B !important; }
    ul[data-testid="stSelectboxVirtualDropdown"] li[role="option"] { background-color: transparent !important; }
    /* The current choice when the list opens, then the row under the mouse or the arrow keys */
    ul[data-testid="stSelectboxVirtualDropdown"] li[role="option"][aria-selected="true"] { background-color: #531DB3 !important; }
    ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
    ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] * { color: #FFB703 !important; font-weight: 600; }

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

    /* Source tabs: two clearly separate, clickable choices */
    div[data-testid="stTabs"] [role="tablist"] { gap: 10px; }
    div[data-testid="stTabs"] button[role="tab"] {
        border: 2px solid #6A2B96 !important; border-radius: 10px !important;
        padding: 6px 18px !important; background-color: #1A0B2B; margin-bottom: 6px;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover { border-color: #FFB703 !important; }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background-color: #531DB3; border-color: #FFB703 !important;
    }
    div[data-testid="stTabs"] button[role="tab"] p { font-size: 16px !important; font-weight: 700 !important; }

    /* Library game list: plain rows inside a coloured frame */
    .st-key-library_list {
        border: 2px solid #6A2B96; border-radius: 10px; padding: 4px 6px !important;
    }
    .st-key-library_list div[data-testid="stRadioGroup"] { gap: 0 !important; }
    .st-key-library_list div[data-testid="stElementContainer"],
    .st-key-library_list div[data-testid="stRadio"],
    .st-key-library_list div[role="radiogroup"] { width: 100% !important; }  /* rows span the frame */
    .st-key-library_list label[data-baseweb="radio"] {
        width: 100%; margin: 0 !important; padding: 5px 8px !important; border-radius: 6px;
        border-bottom: 1px solid rgba(106, 43, 150, 0.35);
    }
    .st-key-library_list label[data-baseweb="radio"]:last-child { border-bottom: none; }
    .st-key-library_list label[data-baseweb="radio"] > div:first-child { display: none !important; }  /* no radio circles */
    .st-key-library_list label[data-baseweb="radio"]:hover { background-color: rgba(255, 183, 3, 0.15); }
    .st-key-library_list label[data-baseweb="radio"]:hover p { color: #FFB703 !important; }
    .st-key-library_list label[data-baseweb="radio"] p { font-size: 15px; }

    /* A game's frame (picked in the library, or above the chat): documents listed without big gaps */
    .st-key-library_selected,
    .st-key-source_bar {
        border: 2px solid #569958; border-radius: 10px; padding: 8px 12px !important;
    }
    .st-key-library_selected div[data-testid="stVerticalBlock"],
    .st-key-source_bar div[data-testid="stVerticalBlock"] { gap: 0.15rem !important; }
    .st-key-library_selected div[data-testid="stCheckbox"] label,
    .st-key-source_bar div[data-testid="stCheckbox"] label { min-height: 0 !important; padding: 1px 0 !important; }
    .st-key-library_selected div[data-testid="stMarkdownContainer"],
    .st-key-source_bar div[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
    .st-key-library_selected div[data-testid="stMarkdownContainer"] p,
    .st-key-source_bar div[data-testid="stMarkdownContainer"] p { margin-bottom: 0 !important; }
    .st-key-library_selected div[data-testid="stButton"] > button,
    .st-key-source_bar div[data-testid="stButton"] > button { width: 100% !important; max-width: 160px; }
    .st-key-library_selected div[data-testid="stButton"] p,
    .st-key-source_bar div[data-testid="stButton"] p { white-space: nowrap; }
    /* Sidebar usage counters: one framed card per provider, each in its own color */
    .st-key-usage_groq, .st-key-usage_gemini, .st-key-usage_voice {
        border: 2px solid; border-radius: 10px; padding: 10px 12px; gap: 0.3rem !important;
    }
    .st-key-usage_groq { border-color: #F55036; }
    .st-key-usage_gemini { border-color: #4285F4; }
    .st-key-usage_voice { border-color: #14B8A6; }
    .st-key-usage_groq div[data-testid="stProgress"] div[role="progressbar"] > div > div > div { background-color: #F55036 !important; }
    .st-key-usage_gemini div[data-testid="stProgress"] div[role="progressbar"] > div > div > div { background-color: #4285F4 !important; }
    .st-key-usage_voice div[data-testid="stProgress"] div[role="progressbar"] > div > div > div { background-color: #14B8A6 !important; }
    .st-key-usage_groq div[data-testid="stMarkdownContainer"],
    .st-key-usage_voice div[data-testid="stMarkdownContainer"],
    .st-key-usage_gemini div[data-testid="stMarkdownContainer"],
    .st-key-usage_groq div[data-testid="stCaptionContainer"],
    .st-key-usage_voice div[data-testid="stCaptionContainer"],
    .st-key-usage_gemini div[data-testid="stCaptionContainer"] { margin-bottom: 0 !important; }

    /* Game image in the sidebar: centred, as large as the sidebar allows */
    .st-key-sidebar_game div { width: 100% !important; }
    .st-key-sidebar_game img {
        display: block; margin: 0 auto; border-radius: 8px;
        width: auto !important; height: auto !important; max-width: min(100%, 240px) !important; max-height: 240px;
    }
    /* No "fullscreen" button on images */
    div[data-testid="stFullScreenFrame"]:has(div[data-testid="stImage"]) div[data-testid="stElementToolbar"] { display: none !important; }

    /* Less empty space above the main section */
    div[data-testid="stMainBlockContainer"] { padding-top: 1.5rem !important; }
    header[data-testid="stHeader"] { background: transparent !important; }

    /* Sticky game name */
    /* 🔊 Listen under each answer */
    .guru-listen {
        background: transparent; color: #B9A9CC; border: 1px solid #531DB3; border-radius: 14px;
        padding: 3px 12px; font-size: 13px; cursor: pointer;
    }
    .guru-listen::before { content: "🔊 Listen"; }
    .guru-listen.speaking::before { content: "⏹ Stop"; }
    .guru-listen:hover, .guru-listen.speaking { color: #FFB703; border-color: #FFB703; }
    .no-speech .guru-listen { display: none; }  /* browsers without a voice */
    /* Tip under the newest answer, only where the browser has just a robotic voice */
    .guru-voice-tip { display: none; color: #B9A9CC; font-size: 13px; margin-left: 10px; }
    .basic-voice .guru-voice-tip { display: inline; }
    div:has([data-testid="stChatMessage"]):has(~ div [data-testid="stChatMessage"]) .guru-voice-tip { display: none; }
    /* "Request removal": a small text link, not a green button */
    .st-key-removal_link div[data-testid="stButton"] > button {
        background: none !important; border: none !important; box-shadow: none !important; transform: none !important;
        width: auto !important; height: auto !important; min-height: 0 !important; padding: 0 !important;
    }
    .st-key-removal_link div[data-testid="stButton"] p { font-size: 13px !important; font-weight: 400 !important; color: #B9A9CC !important; text-decoration: underline; }
    .sticky-game-name { position: sticky; top: 0; background-color:#08010D; color:#FFB703; padding:5px; z-index:1000; font-size: 40px; font-weight: bold; }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------
# Admin page: open the app with ?admin at the end of its address
# ---------------------------
if "admin" in st.query_params:
    import admin_page
    admin_page.render(DATABASE_URL)
    st.stop()


# ---------------------------
# Session state defaults
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_uploaded_files" not in st.session_state:
    st.session_state.last_uploaded_files = []

if "active_game" not in st.session_state:
    st.session_state.active_game = None  # the library game being chatted about, if any

if "library_game" not in st.session_state:
    st.session_state.library_game = None  # game selected in the library tab

if "file_uploader_key" not in st.session_state:
    st.session_state.file_uploader_key = 0  # used to reset uploader

if "pdfs_processed" not in st.session_state:
    st.session_state.pdfs_processed = False

if "processing_pdfs" not in st.session_state:
    st.session_state.processing_pdfs = False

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
OPENAI_MODEL = openai_cfg.get("model") or os.getenv("OPENAI_MODEL", "gpt-6-luna")

GEMINI_API_KEY = gemini_cfg.get("api_key") or os.getenv("GEMINI_API_KEY", "")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
GEMINI_MODEL = gemini_cfg.get("model") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# In order of preference: the first is the default, the others step in when it fails.
AVAILABLE_PROVIDERS = []
if OPENAI_API_KEY:
    AVAILABLE_PROVIDERS.append("OpenAI")
if GROQ_API_KEY:
    AVAILABLE_PROVIDERS.append("Groq")
if GEMINI_API_KEY:
    AVAILABLE_PROVIDERS.append("Gemini")

if not AVAILABLE_PROVIDERS:
    AVAILABLE_PROVIDERS = ["Groq"]

if st.session_state.get("llm_provider") not in AVAILABLE_PROVIDERS:
    st.session_state.llm_provider = AVAILABLE_PROVIDERS[0]

# ---------------------------
# App header
# ---------------------------
col1, col2 = st.columns([6, 23])
with col1:
    st.image("assets/images/guru_logo.png", width=90)
with col2:
    st.markdown("<h1 style='color:#FAFAFA; margin-top: 15px;'>BoardGame Guru</h1>", unsafe_allow_html=True)

st.write("Find your game's rulebook in the library, or upload your own PDF, and ask questions about the rules!")
st.caption("📘 English only: rulebooks and questions should be in English.")






# ---------------------------
# Sidebar: Reset button & Game Name display
# ---------------------------
@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=100)
def _box_art(url):
    """The game's full-size BGG image shrunk to 480 px: sharp in the sidebar, but about 60 KB
    instead of up to several MB. None if it can't be loaded (the thumbnail is used instead)."""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as image:
            if image.mode != "RGB":  # put transparent images on white, since JPEG has no transparency
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba)
            image.thumbnail((480, 480))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()
    except Exception as e:
        print(f"Could not load box art: {type(e).__name__}")
        return None


with st.sidebar:
    active_game = st.session_state.active_game
    game_name = active_game["title"] if active_game else (
        st.session_state.get("loaded_name") or st.session_state.get("upload_game_name", ""))
    box_art = active_game and (_box_art(active_game.get("image")) or active_game.get("thumbnail"))
    if box_art:
        with st.container(key="sidebar_game"):  # centred and sized in the CSS
            st.image(box_art)
    if game_name:
        st.markdown(f"<h3 style='color:#FFB703; font-size:20px; text-align:center; margin-bottom: 2px !important; font-family:Comic Sans MS;'>{escape(game_name)}</h3>",
                    unsafe_allow_html=True)
    st.markdown("---")
    st.selectbox("Model Provider", AVAILABLE_PROVIDERS, key="llm_provider")
    if len(AVAILABLE_PROVIDERS) == 1:
        st.caption(f"Only {AVAILABLE_PROVIDERS[0]} is configured in this deployment.")
    if st.button("🧹 Reset Chat", key="reset"):
        st.session_state.messages = []
        st.session_state.last_uploaded_files = []
        st.session_state.active_game = None
        st.session_state.library_game = None
        st.session_state.pop("upload_game_name", None)
        st.session_state.file_uploader_key += 1
        st.session_state.pdfs_processed = False
        st.session_state.processing_pdfs = False
        st.session_state.pop("index", None)
        st.session_state.pop("all_chunks", None)
        st.session_state.pop("loaded_files", None)
        st.session_state.pop("loaded_name", None)
        st.session_state.choosing_source = False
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
@st.cache_data(show_spinner=False)
def _small_png_base64(path, size):
    """A logo shrunk to the size it is shown at. Full-size images embedded in the page
    made every click slow, because the browser re-reads the whole HTML each time."""
    with Image.open(path) as image:
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode()


with st.sidebar:
    _app_dir = os.path.dirname(os.path.abspath(__file__))
    scout_logo_path = os.path.join(_app_dir, "assets", "images", "scout_logo.png")
    broke_logo_path = os.path.join(_app_dir, "assets", "images", "broke_logo.png")


    def render_sidebar_promo_card(image_path, target_url, title, description, width=48):
        image_html = ""
        if os.path.exists(image_path):
            encoded_image = _small_png_base64(image_path, width * 2)  # 2x for sharp high-DPI screens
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
# Sidebar: free daily usage, per provider
# ---------------------------
GROQ_TOKENS_PER_DAY = 200_000  # Groq free-tier limit
# Google limits free requests (not tokens) per day and shows the number only in AI Studio,
# so it is set by hand in the secrets. Without it the app shows a plain count.
GEMINI_REQUESTS_PER_DAY = int(gemini_cfg.get("daily_requests") or 0)
USAGE_TIMEZONES = {"Groq": "UTC", "Voice": "UTC", "Gemini": "America/Los_Angeles"}  # each provider's day


def _usage_day(provider):
    return datetime.now(ZoneInfo(USAGE_TIMEZONES[provider])).date()


@st.cache_data(ttl=guru_cache.QUIET_TTL, show_spinner=False, max_entries=10)
def _cached_daily_usage(provider, day):
    """Raises if the database can't be reached, so that a failure is never kept."""
    return guru_db.get_daily_usage(DATABASE_URL, provider, day)


def load_daily_usage(provider):
    """(tokens, requests) used today, or None if the database can't be reached."""
    if not DATABASE_URL:
        return None
    try:
        return _cached_daily_usage(provider, _usage_day(provider))
    except Exception as e:
        print(f"Could not read token usage: {type(e).__name__}")
        return None


def record_daily_usage(provider, tokens):
    """Add one request and its tokens to the provider's total for today."""
    if not DATABASE_URL:
        return
    try:
        guru_db.add_daily_usage(DATABASE_URL, provider, tokens, _usage_day(provider))
        _cached_daily_usage.clear()
    except Exception as e:
        print(f"Could not record token usage: {type(e).__name__}")


def _reset_time_greek(provider):
    """When the provider's next day starts, in Greek time (it shifts with daylight saving)."""
    midnight = datetime.combine(
        _usage_day(provider) + timedelta(days=1), datetime.min.time(), tzinfo=ZoneInfo(USAGE_TIMEZONES[provider])
    )
    return midnight.astimezone(ZoneInfo("Europe/Athens")).strftime("%H:%M")


def render_daily_usage(provider, limit, unit, title=None):
    st.markdown(f"**{title or provider}** · free {unit} today")
    usage = load_daily_usage(provider)
    if usage is None:
        st.caption("Usage counter is unavailable right now.")
        return
    used = usage[0] if unit == "tokens" else usage[1]
    if limit:
        share = min(used / limit, 1.0)
        st.progress(share, text=f"{used:,} of {limit:,} ({share * 100:.1f}%)")
    else:
        st.markdown(f"{used:,} used")
    reset = _reset_time_greek(provider)
    if provider == "Voice":  # Groq gives back a recording every few minutes, not all at midnight
        st.caption(f"Refills little by little · count restarts at {reset} Greek time")
    else:
        st.caption(f"Resets at {reset} Greek time")


with st.sidebar:
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown("### 📊 Daily Usage")
    if "Groq" in AVAILABLE_PROVIDERS:
        with st.container(key="usage_groq"):
            render_daily_usage("Groq", GROQ_TOKENS_PER_DAY, "tokens")
    if GROQ_API_KEY:
        with st.container(key="usage_voice"):
            render_daily_usage("Voice", guru_voice.REQUESTS_PER_DAY, "recordings", "🎤 Voice")
    if "Gemini" in AVAILABLE_PROVIDERS:
        with st.container(key="usage_gemini"):
            render_daily_usage("Gemini", GEMINI_REQUESTS_PER_DAY, "requests")


REQUEST_TIMEOUT = (10, 45)  # seconds to connect, and to wait for the next piece of the answer
HISTORY_TURNS = 2  # previous question/answer pairs sent along for follow-up questions
BUSY_RETRY_DELAY = 2  # seconds to wait before the single retry when a provider is overloaded (503)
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
        if provider in ("Groq", "Gemini"):
            return (
                f"⚠️ The {provider} usage limit has been reached. Please try again in a few minutes. "
                "If the day limit has been reached, try again tomorrow or choose another Model Provider."
            )
        return f"⚠️ {provider} rate limit reached. Please try again shortly."
    if code in (400, 413):
        return (
            f"⚠️ {provider} could not process this request, usually because it is too large. "
            "Try a shorter question or process fewer PDFs."
        )
    if code == 503:
        return (
            f"⚠️ {provider} is very busy right now. This is usually temporary: "
            "please try again in a minute or choose another Model Provider."
        )
    return f"❌ API Error ({code}): {response.text[:500]}"


def _post_stream(url, headers, payload):
    """Send a streaming request, retrying once if the provider is overloaded (503)."""
    response = requests.post(url, headers=headers, json=payload, stream=True, timeout=REQUEST_TIMEOUT)
    if response.status_code == 503:
        response.close()
        time.sleep(BUSY_RETRY_DELAY)
        response = requests.post(url, headers=headers, json=payload, stream=True, timeout=REQUEST_TIMEOUT)
    return response


def _record_groq_usage(usage):
    """Add the tokens one Groq response used to the daily counter."""
    if not usage:
        return
    used = usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0))
    if used:
        record_daily_usage("Groq", int(used))


def _stream_responses_api(provider, url, api_key, model, prompt, max_tokens, temperature, track_usage=False):
    """Stream text from an OpenAI-style Responses API (used by both Groq and OpenAI).

    A temperature of None is left out of the request.
    """
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_tokens,
        "stream": True,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    try:
        with _post_stream(url, headers, payload) as response:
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


def openai_stream(prompt, max_tokens=250, temperature=None):
    if not OPENAI_API_KEY:
        yield "❌ OpenAI API key is missing. Add openai.api_key in Streamlit secrets or set OPENAI_API_KEY."
        return
    # GPT-6 Luna refuses requests that set a temperature.
    yield from _stream_responses_api(
        "OpenAI", OPENAI_API_URL, OPENAI_API_KEY, OPENAI_MODEL, prompt, max_tokens, temperature=None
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
        with _post_stream(url, headers, payload) as response:
            if response.status_code != 200:
                yield _http_error_message("Gemini", response)
                return

            got_text = False
            tokens = 0
            try:
                for event in _sse_events(response):
                    tokens = event.get("usageMetadata", {}).get("totalTokenCount") or tokens  # running total
                    for candidate in event.get("candidates", []):
                        for part in candidate.get("content", {}).get("parts", []):
                            if part.get("text") and not part.get("thought"):
                                got_text = True
                                yield part["text"]
            finally:  # an answer cut short still counts as a request
                record_daily_usage("Gemini", tokens)

            if not got_text:
                yield "⚠️ Unexpected response format from Gemini. Please try again."

    except requests.exceptions.RequestException as e:
        yield f"❌ Network error while contacting Gemini ({type(e).__name__}). Please try again."


PROVIDER_STREAMS = {"OpenAI": openai_stream, "Groq": groq_stream, "Gemini": gemini_stream}


def llm_stream(prompt, max_tokens=250, temperature=0):
    """Stream the answer from the chosen provider, or from the next one that works.

    A provider that fails sends an error message as its first piece. st.session_state.answer_note
    says when another provider answered. If all of them fail, the chosen one's error is shown.
    """
    chosen = st.session_state.llm_provider
    st.session_state.answer_note = ""
    st.session_state.answered_by = None
    chosen_error = ""
    for provider in [chosen] + [p for p in AVAILABLE_PROVIDERS if p != chosen]:
        stream = PROVIDER_STREAMS[provider](prompt, max_tokens=max_tokens, temperature=temperature)
        first_piece = next(stream, "")
        if first_piece and not _is_error_message(first_piece):
            st.session_state.answered_by = provider
            if provider != chosen:
                st.session_state.answer_note = f"Answered by {provider}, because {chosen} isn't available right now."
            yield first_piece
            yield from stream
            return
        print(f"{provider} failed to answer")
        chosen_error = chosen_error or first_piece
    yield chosen_error or "⚠️ No answer arrived. Please try again."


PROVIDER_MODELS = {"OpenAI": OPENAI_MODEL, "Groq": GROQ_MODEL, "Gemini": GEMINI_MODEL}


def _is_error_message(text):
    return text.startswith(("⚠️", "❌"))


# ---------------------------
# Activity: what visitors use, for the owner's admin page
# ---------------------------
def _is_counted():
    """Not the owner's own use (the ?uncounted address, or signed in as admin), nor tests on this computer."""
    if not DATABASE_URL or "uncounted" in st.query_params or st.session_state.get("admin_ok"):
        return False
    is_local = re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])([:/]|$)", st.context.url or "")
    return not is_local or bool(os.getenv("GURU_COUNT_LOCAL"))


def record_activity(kind, **details):
    """Save what this visitor did, without who they are. Never delays or breaks the app."""
    if not _is_counted():
        return
    if "visit_id" not in st.session_state:
        st.session_state.visit_id = guru_activity.new_id()
    if kind != "no_match":
        game = st.session_state.active_game
        details.update(source="library" if game else "own_pdf", bgg_id=game["bgg_id"] if game else None)
    guru_activity.record(DATABASE_URL, kind=kind, visit_id=st.session_state.visit_id, **details)


def record_missing_game(search):
    """Save a search that found no game, once per visit."""
    search = search.strip().lower()
    noted = st.session_state.setdefault("missing_searches", set())
    if len(search) >= 3 and search not in noted and len(noted) < guru_activity.MAX_SEARCHES_PER_VISIT:
        noted.add(search)
        record_activity("no_match", typed=search)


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
    model = guru_cache.load_embedding_model()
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
            if msg["role"] == "assistant":
                st.empty()  # the spinner's slot: without it the last answer shows twice during the next one
            st.markdown(_show_dollars(msg["content"]))
            if msg["role"] == "assistant":
                _listen_button(msg["content"])
                if msg.get("note"):
                    st.caption(msg["note"])

    # Generate only when the last message is from the user
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        asked = st.session_state.messages[-1]
        question = asked["content"]
        # Saved now and completed below, so a question whose visitor leaves early is kept too.
        activity = {"id": asked.setdefault("activity_id", guru_activity.new_id()), "typed": question,
                    "spoken": asked.get("spoken", False), "chosen_provider": st.session_state.llm_provider}
        record_activity("question", **activity)
        started = time.monotonic()
        history = st.session_state.messages[:-1]
        with st.chat_message("assistant"):
            with st.spinner("Meditating..."):
                stream = _rag_stream(question, history)
                first_piece = next(stream, "")
            answer = _show_streamed_answer(first_piece, stream)
            answered_by = st.session_state.answered_by
            record_activity("question", **activity, answered_by=answered_by, model=PROVIDER_MODELS.get(answered_by),
                            seconds=round(time.monotonic() - started, 1),
                            outcome=guru_activity.question_outcome(answer, _is_error_message(answer)))
            _listen_button(answer)
            note = st.session_state.get("answer_note", "")
            if note:
                st.caption(note)
        st.session_state.messages.append({"role": "assistant", "content": answer, "note": note})


def _listen_button(answer):
    """A 🔊 button that reads the answer aloud in the browser, see assets/listen.html."""
    if not _is_error_message(answer):
        st.html('<button type="button" class="guru-listen" title="Read this answer aloud, or stop"></button>'
                '<span class="guru-voice-tip">For a better voice, open this page in Chrome or Edge.</span>')


# The line-break tag some models write, or the start of one still arriving at the end of the text.
_BR_TAG = re.compile(r"[ \t]*<br\s*/?>[ \t]*", re.IGNORECASE)
_UNFINISHED_BR_TAG = re.compile(r"[ \t]*<(?:b(?:r\s*/?)?)?$", re.IGNORECASE)


def _tidy_line_breaks(answer):
    """Replace the <br> tags models put in answers, which Streamlit would show as plain text.

    A table row must stay on one line, so there the parts are separated by bullets instead.
    HTML stays switched off: an uploaded PDF could make the model write any tag.
    """
    if "<" not in answer:
        return answer
    lines = []
    for line in answer.split("\n"):
        if "|" in line:
            line = re.sub(rf"(?:{_BR_TAG.pattern})+(?=\||$)", " ", line, flags=re.IGNORECASE)  # nothing follows
            line = re.sub(rf"(?:{_BR_TAG.pattern})+(?:[-–—•*]\s+)?", " • ", line, flags=re.IGNORECASE)
        else:
            line = _BR_TAG.sub("  \n", line)
        lines.append(line)
    return "\n".join(lines)


# What to leave alone (code, already escaped signs, real formulas like $\rightarrow$), or a $ sign to escape.
_KEEP_OR_DOLLAR = re.compile(r"(`+).*?\1|\\\$|\$(?=\S)[^$\n]*\\[A-Za-z]+[^$\n]*(?<=\S)\$|(?P<dollar>\$)", re.DOTALL)


def _show_dollars(text):
    """Escape $ signs for display: Streamlit would show the text between two prices as a formula."""
    return _KEEP_OR_DOLLAR.sub(lambda m: r"\$" if m["dollar"] else m[0], text)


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
            placeholder.markdown(_show_dollars(_tidy_line_breaks(_UNFINISHED_BR_TAG.sub("", answer))) + " ▌")
            last_update = now
    answer = _tidy_line_breaks(answer)
    placeholder.markdown(_show_dollars(answer))
    return answer


@st.cache_data(show_spinner=False, max_entries=20, ttl=6 * 3600)
def extract_pdf_pages(file_data):
    """Return (file name, list of page texts) for each PDF."""
    return [(file_name, guru_text.extract_pages(content)) for file_name, content in file_data]


# ---------------------------
# Rulebook sources: the library, or the user's own PDFs
# ---------------------------
LOGO_PATH = "assets/images/guru_logo.png"
ADMIN_URL = "https://boardgame-guru.streamlit.app/?admin"
BGG_LOGO_PATH = "assets/images/powered_by_bgg.png"


def start_chat(chunks, embeddings, active_game=None, loaded_files=(), loaded_name="", warnings=()):
    """Make these chunks the ones the Guru answers from, and start a fresh chat."""
    st.session_state.index = guru_cache.build_faiss_index(embeddings)
    st.session_state.all_chunks = chunks
    st.session_state.pdfs_processed = True
    st.session_state.active_game = active_game
    st.session_state.loaded_files = list(loaded_files)
    st.session_state.loaded_name = loaded_name  # kept here: widget values are dropped while the tabs are hidden
    st.session_state.pdf_warnings = list(warnings)
    st.session_state.messages = []
    st.session_state.choosing_source = False
    record_activity("open")


def _document_label(doc):
    label = doc["title"]
    if doc["edition"]:
        label += f" ({doc['edition']})"
    if not doc["is_current"]:
        label += " · older edition"
    return label


def _official_links(documents, bgg_id):
    """'Official: Rulebook ↗ · FAQ ↗', saying which links are archived copies or BGG pages.

    A document without a source link points to the game's BGG page instead.
    """
    links, all_official = [], True
    for d in documents:
        if d["source_url"]:
            kind = guru_library.source_kind(d["source_url"])
            url = d["source_url"].replace("(", "%28").replace(")", "%29")
            note = "" if kind == "official" else f" ({guru_library.SOURCE_KINDS[kind]})"
        else:
            url = f"https://boardgamegeek.com/boardgame/{bgg_id}"
            note = " (no public copy online, game page on BGG)"
        if note:
            all_official = False
        links.append(f"[{escape(d['title'])} ↗]({url}){note}")
    if not links:
        return ""
    return ("Official: " if all_official else "Sources: ") + " · ".join(links)


@st.fragment  # opening the list or picking a game reruns only this tab, not the whole page
def render_library_tab():
    if not DATABASE_URL:
        st.info("The library isn't available in this deployment. Use the **Upload your own PDF** tab.")
        return
    try:
        games = guru_cache.library_games(DATABASE_URL)
    except Exception as e:
        print(f"Library search failed: {type(e).__name__}")
        st.warning("The library can't be reached right now. You can still use the **Upload your own PDF** tab.")
        return
    if not games:
        st.info("The library is empty for now. Use the **Upload your own PDF** tab.")
        return

    known = {g["bgg_id"] for g in games}
    if st.session_state.library_game and st.session_state.library_game["bgg_id"] not in known:
        st.session_state.library_game = None  # removed from the library since it was picked

    col_search, col_browse = st.columns([5, 2], vertical_alignment="center")
    with col_search:
        query = st.text_input(
            "Search the library", placeholder=f"🔍 Search {len(games)} games by name...",
            label_visibility="collapsed", key="library_query",
        )
    with col_browse:
        is_open = st.session_state.get("library_open", False)
        st.button("✖ Hide list" if is_open else "📋 Show all", key="library_toggle",
                  on_click=_toggle_library_list)

    # The list stays closed unless the user is searching or asked to browse.
    if st.session_state.get("library_open") or query.strip():
        matches = _matching_games(games, query)
        if not matches:
            record_missing_game(query)
            noted = " We've noted your search, to see which games to add next." if _is_counted() else ""
            st.caption(f"“{query.strip()}” isn't in the library yet. Use the **Upload your own PDF** tab.{noted}")
            return
        by_label = {}
        for game in matches:
            label = f"{game['title']} ({game['year_published'] or '?'})"
            if label in by_label:  # two games with the same name and year
                label += f" · BGG #{game['bgg_id']}"
            by_label[label] = game
        # A scroll box keeps the list short once the library grows.
        list_height = 8 * 30 if len(by_label) > 8 else "content"
        with st.container(height=list_height, border=False, key="library_list"):
            st.radio("Pick your game", list(by_label), index=None, label_visibility="collapsed",
                     key="library_pick", on_change=_pick_library_game, args=(by_label,))
    elif st.session_state.library_game:
        render_library_documents(st.session_state.library_game)
    else:
        st.caption("Type a game's name, or click **Show all** to browse the library. "
                   "Not there? Use the **Upload your own PDF** tab.")


def _toggle_library_list():
    st.session_state.library_open = not st.session_state.get("library_open", False)


def _pick_library_game(by_label):
    """Remember the picked game and close the list so it stops taking space."""
    picked = st.session_state.get("library_pick")
    if picked in by_label:
        st.session_state.library_game = by_label[picked]
    st.session_state.pop("library_pick", None)
    st.session_state.library_open = False
    st.session_state.library_query = ""


def _matching_games(games, query):
    """Games whose title contains every typed word, allowing small typos ("wingspn")."""
    words = query.lower().split()
    if not words:
        return games

    def word_matches(word, title_words):
        return any(word in t or SequenceMatcher(None, word, t).ratio() >= 0.75 for t in title_words)

    return [g for g in games
            if all(word_matches(w, g["title"].lower().replace(":", " ").split()) for w in words)]


def render_library_documents(game):
    documents = guru_cache.library_documents(DATABASE_URL, game["bgg_id"])
    with st.container(border=False, key="library_selected"):  # framed, see the CSS
        col_image, col_docs, col_button = st.columns([1, 6, 2], vertical_alignment="center")
        with col_image:
            st.image(game["thumbnail"] or LOGO_PATH, width=56)
        with col_docs:
            year = f" ({game['year_published']})" if game.get("year_published") else ""
            name = f"**{escape(game['title'])}**{year}"
            if len(documents) == 1:
                chosen = documents
                st.markdown(f"{name} · {_document_label(documents[0])}")
            else:
                st.markdown(name)
                chosen = [
                    doc for doc in documents
                    if st.checkbox(_document_label(doc), value=doc["is_current"], key=f"library_doc_{doc['id']}")
                ]
            links = _official_links(documents, game["bgg_id"])
            if links:
                st.caption(links)
        with col_button:
            load = st.button("📖 Load", key=f"library_load_{game['bgg_id']}", disabled=not chosen)

    if load:
        with st.spinner(f"Loading {game['title']}..."):
            ids = tuple(sorted(doc["id"] for doc in chosen))
            chunks, embeddings = guru_cache.library_chunks(DATABASE_URL, ids)
        if not chunks:
            st.error("These documents have no text stored. Please tell the app owner.")
            return
        start_chat(chunks, embeddings, active_game={**game, "documents": chosen})
        st.rerun()


def render_upload_tab():
    st.text_input("Board Game Name:", key="upload_game_name")
    uploaded_files = st.file_uploader(
        "Upload one or more rulebook PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.file_uploader_key}"
    )
    if not uploaded_files:
        return

    st.caption(f"Selected files: {len(uploaded_files)}")
    suggestion = render_suggestion_fields(uploaded_files) if DATABASE_URL else None
    if not st.button("⚙️ Process PDFs", disabled=st.session_state.processing_pdfs):
        return
    if suggestion and suggestion["problem"]:
        st.error(f"{suggestion['problem']} Or untick the box to chat without suggesting the rulebook.")
        return

    st.session_state.last_uploaded_files = [f.name for f in uploaded_files]
    st.session_state.processing_pdfs = True

    status_box = st.status("Processing PDFs...", expanded=True)
    try:
        status_box.write("Reading and extracting text from uploaded PDFs...")
        file_data = tuple((f.name, f.getvalue()) for f in uploaded_files)
        pdf_pages = extract_pdf_pages(file_data)

        status_box.write("Splitting rulebook content into retrievable chunks...")
        all_chunks = []
        readable_files = []
        pdf_warnings = []
        for name, pages in pdf_pages:
            # Scanned rulebooks are images of pages: pypdf finds (almost) no text in them.
            if guru_text.is_scanned(pages):
                pdf_warnings.append(
                    f"⚠️ '{name}' contains no readable text (it is probably a scanned image) and was skipped."
                )
                continue
            readable_files.append(name)
            all_chunks.extend({**chunk, "source": name} for chunk in guru_text.chunk_pages(pages))

        if not all_chunks:
            raise ValueError(
                "None of the uploaded PDFs contain readable text. "
                "Scanned rulebooks are not supported yet: please upload a PDF with selectable text."
            )

        status_box.write("Building embeddings and search index...")
        embeddings = guru_cache.embed_chunks(tuple(chunk["text"] for chunk in all_chunks))
        start_chat(all_chunks, embeddings, loaded_files=readable_files,
                   loaded_name=st.session_state.get("upload_game_name", ""), warnings=pdf_warnings)
        if suggestion:
            status_box.write("Sending your suggestion for the library...")
            position = suggestion["file"]
            st.session_state.suggestion_result = send_suggestion(
                suggestion, *file_data[position], pages=pdf_pages[position][1])
        status_box.update(label="PDF processing complete", state="complete", expanded=False)
    except Exception as e:
        st.session_state.pdfs_processed = False
        status_box.update(label="PDF processing failed", state="error", expanded=True)
        st.error(f"Failed while processing PDFs: {e}")
        return
    finally:
        st.session_state.processing_pdfs = False
    st.rerun()


def render_suggestion_fields(uploaded_files):
    """The opt-in 'suggest for the library' fields. None if not ticked, else the details to send.

    "problem" says what is still missing, or is empty.
    """
    if not st.checkbox("Also suggest this rulebook for the library", key="suggest_on",
                       help="The app owner checks every suggestion before it appears in the library."):
        return None
    with st.container(border=True, key="suggestion"):
        st.caption("English rulebooks only. Other users will chat with its text and get your source link, "
                   "never the PDF itself.")
        file = 0
        if len(uploaded_files) > 1:
            file = st.selectbox("Which PDF?", range(len(uploaded_files)), key="suggest_file",
                                format_func=lambda i: uploaded_files[i].name)

        name = st.text_input("Find the game on BoardGameGeek", key="suggest_game_query",
                             placeholder=st.session_state.get("upload_game_name") or "e.g. Wingspan")
        name = name.strip() or st.session_state.get("upload_game_name", "").strip()
        games = {}
        if name:
            try:
                games = {g["bgg_id"]: g for g in guru_cache.search_bgg_games(DATABASE_URL, name)}
            except Exception as e:
                print(f"BGG game search failed: {type(e).__name__}")
        bgg_id = None
        if games:  # an empty picker would remember "nothing picked" after games are found
            bgg_id = st.selectbox("Exact game", list(games), key="suggest_game",
                                  format_func=lambda i: guru_library.game_label(games[i]))
        elif name:
            st.caption("No BoardGameGeek game matches that name. Try another spelling.")

        col_type, col_edition = st.columns(2)
        doc_type = col_type.selectbox("Document type", list(guru_library.DOC_TYPES), key="suggest_type",
                                      format_func=guru_library.DOC_TYPES.get)
        edition = col_edition.text_input("Edition or version (optional)", key="suggest_edition",
                                         max_chars=guru_submissions.MAX_EDITION_CHARS)
        source_url = st.text_input("Source link", key="suggest_link", max_chars=guru_submissions.MAX_LINK_CHARS,
                                   placeholder="https://... the publisher's page or the BGG Files page").strip()
        note = st.text_input("Note for the app owner (optional)", key="suggest_note",
                             max_chars=guru_submissions.MAX_NOTE_CHARS)

    problem = ""
    if bgg_id is None:
        problem = "Pick the game of the rulebook you are suggesting."
    elif not guru_submissions.is_web_link(source_url):
        problem = "Add the source link: a full web address starting with https://."
    return {"problem": problem, "file": file, "bgg_id": bgg_id, "doc_type": doc_type,
            "edition": edition, "source_url": source_url, "note": note,
            "game": guru_library.game_label(games[bgg_id]) if bgg_id is not None else ""}


def _suggestion_message(suggestion, data, pages, result):
    """The Telegram text that tells the owner about a new suggestion."""
    edition = f" ({suggestion['edition'].strip()})" if suggestion["edition"].strip() else ""
    lines = [
        "📥 New rulebook suggestion",
        suggestion["game"],
        f"{guru_library.DOC_TYPES[suggestion['doc_type']]}{edition} · {len(pages)} pages · {len(data) / 1e6:.1f} MB"
        + ("" if result["file_saved"] else " · PDF not stored"),
        f"Source: {suggestion['source_url']}",
    ]
    if suggestion["note"].strip():
        lines.append(f"Note: {suggestion['note'].strip()}")
    return "\n".join(lines + ["", f"Review: {ADMIN_URL}"])


def send_suggestion(suggestion, file_name, data, pages):
    """Save the suggestion. Returns (sent, message) and never raises, so the chat always starts."""
    sent = st.session_state.get("suggestions_sent", 0)
    if sent >= guru_submissions.MAX_PER_VISIT:
        return False, f"You can suggest up to {guru_submissions.MAX_PER_VISIT} rulebooks per visit."
    try:
        result = guru_submissions.submit(
            DATABASE_URL, data, file_name, pages,
            **{k: suggestion[k] for k in ("bgg_id", "doc_type", "edition", "source_url", "note")},
        )
    except guru_library.DocumentRejected as e:
        return False, str(e)
    except Exception as e:
        print(f"Saving a suggestion failed: {type(e).__name__}")
        return False, "The library can't be reached right now. Please try again later."
    st.session_state.suggestions_sent = sent + 1
    # Already saved: if Telegram fails, the suggestion still waits on the admin page.
    guru_telegram.notify(st.secrets.get("telegram", {}), _suggestion_message(suggestion, data, pages, result))
    if result["file_saved"]:
        return True, "Thank you! Your rulebook was sent for review."
    return True, ("Thank you! Your suggestion was sent for review. The PDF is too large to store, "
                  "so the app owner will get it from your source link.")


@st.dialog("Request removal of a rulebook")
def removal_dialog():
    if st.session_state.pop("removal_sent", False):
        st.success("Thank you. Your request was sent, and we will answer by email.")
        return
    try:
        games = {g["bgg_id"]: g for g in guru_cache.library_games(DATABASE_URL)}
    except Exception as e:
        print(f"Library list failed: {type(e).__name__}")
        st.warning("The library can't be reached right now. Please try again later.")
        return
    st.caption("For publishers and authors. The app owner reads every request.")
    with st.form("removal_form", border=False):
        bgg_id = st.selectbox("Game", list(games), index=None, placeholder="Pick or type the game's name",
                              format_func=lambda i: f"{games[i]['title']} ({games[i]['year_published'] or '?'})")
        reason = st.text_area("Reason, and your role (for example publisher or author)",
                              max_chars=guru_removals.MAX_REASON_CHARS)
        email = st.text_input("Your email", max_chars=guru_removals.MAX_EMAIL_CHARS)
        st.caption("Your email is used only to answer this request and is deleted once it is handled.")
        submitted = st.form_submit_button("Send request")
    if not submitted:
        return
    sent = st.session_state.get("removals_sent", 0)
    if sent >= guru_removals.MAX_PER_VISIT:
        st.error(f"You can send up to {guru_removals.MAX_PER_VISIT} requests per visit.")
        return
    try:
        guru_removals.add_request(DATABASE_URL, bgg_id=bgg_id, reason=reason, contact_email=email)
    except guru_removals.RequestRefused as e:
        st.error(str(e))
        return
    except Exception as e:
        print(f"Saving a removal request failed: {type(e).__name__}")
        st.error("The request couldn't be saved right now. Please try again later.")
        return
    st.session_state.removals_sent = sent + 1
    # Without the email address or the reason, which may contain personal details.
    guru_telegram.notify(st.secrets.get("telegram", {}),
                         f"⚠️ Removal request\n{games[bgg_id]['title']}\n\nRead it: {ADMIN_URL}")
    st.session_state.removal_sent = True
    st.rerun(scope="fragment")


def render_source_bar():
    """One compact line saying what the Guru is reading, with a button to change it."""
    game = st.session_state.active_game
    with st.container(border=False, key="source_bar"):  # framed, see the CSS
        col_image, col_info, col_button = st.columns([1, 5, 2], vertical_alignment="center")
        with col_image:
            image = (game.get("thumbnail") if game else None) or LOGO_PATH
            st.image(image, width=56)
        with col_info:
            if game:
                year = f" ({game['year_published']})" if game.get("year_published") else ""
                st.markdown(f"**{escape(game['title'])}**{year} · " + ", ".join(_document_label(d) for d in game["documents"]))
                links = _official_links(game["documents"], game["bgg_id"])
                if links:
                    st.caption(links)
            else:
                name = st.session_state.get("loaded_name") or "Your rulebook"
                files = st.session_state.get("loaded_files", [])
                st.markdown(f"**{escape(name)}** · {len(files)} uploaded PDF(s)")
                st.caption(", ".join(escape(f) for f in files))
        with col_button:
            if st.button("🔄 Change game", key="change_source"):
                st.session_state.choosing_source = True
                st.rerun()


if st.session_state.pdfs_processed and not st.session_state.get("choosing_source"):
    render_source_bar()
else:
    if st.session_state.pdfs_processed and st.button("↩ Back to chat", key="keep_source"):
        st.session_state.choosing_source = False
        st.rerun()
    tab_library, tab_upload = st.tabs(["📚 Search uploaded games", "📤 Upload your own PDF"])
    with tab_library:
        render_library_tab()
    with tab_upload:
        render_upload_tab()
    if os.path.exists(BGG_LOGO_PATH):
        st.markdown(
            f'<a href="https://boardgamegeek.com" target="_blank" rel="noopener noreferrer">'
            f'<img src="data:image/png;base64,{base64.b64encode(open(BGG_LOGO_PATH, "rb").read()).decode()}" '
            f'width="100" alt="Powered by BGG"></a>',
            unsafe_allow_html=True,
        )
    if DATABASE_URL:
        with st.container(key="removal_link"):
            if st.button("Rights holder? Request removal of a rulebook", key="removal_open"):
                st.session_state.pop("removal_sent", None)
                removal_dialog()
    st.stop()  # the chat appears once rulebooks are loaded

for msg in st.session_state.get("pdf_warnings", []):
    st.warning(msg)

suggestion_result = st.session_state.pop("suggestion_result", None)  # shown once
if suggestion_result:
    suggestion_sent, message = suggestion_result
    if suggestion_sent:
        st.success(f"📚 {message}")
    else:
        st.warning(f"Your rulebook wasn't suggested for the library: {message} You can still chat with it here.")


# ---------------------------
# Chat section
# ---------------------------
st.markdown(
    "<hr style='border:1px solid cyan; margin:8px 0 8px 0;'>"
    "<h3 style='color:#00FFFF; margin:0; padding:0;'>💬 Chat with the Guru</h3>",
    unsafe_allow_html=True,
)
st.caption(f"Active provider: {st.session_state.llm_provider}"
           + (" · 🎤 You can ask by voice, in English. Recordings are sent to Groq to become text; "
              "this app doesn't keep them." if GROQ_API_KEY else ""))
if DATABASE_URL and not _is_counted():
    st.caption("🙈 Not counted: what you do here isn't saved in the activity list.")
elif st.session_state.active_game:
    st.caption("📝 Your questions, typed or spoken, are saved without your name to help improve the app. "
               "Please don't include personal details.")


def _question_from(submission):
    """(question, problem, spoken) from the chat box: typed text, a recording, or both."""
    if not submission:
        return "", "", False
    if isinstance(submission, str):  # no microphone without a Groq key
        return submission.strip(), "", False
    typed, recording = submission.text.strip(), submission.audio
    if recording is None:
        return typed, "", False
    game = st.session_state.active_game
    name = game["title"] if game else st.session_state.get("loaded_name", "")
    st.toast("Listening to your question...", icon="🎤")  # visible wherever the chat is scrolled to
    try:
        spoken = guru_voice.transcribe(GROQ_API_KEY, recording.getvalue(), name,
                                       on_request=lambda: record_daily_usage("Voice", 0))
    except guru_voice.VoiceError as e:
        return typed, str(e), False
    return f"{typed} {spoken}".strip(), "", True


# Chat input at the main script level so Streamlit keeps it sticky at the bottom.
# With a Groq key it also has a microphone button.
query, voice_problem, was_spoken = _question_from(
    st.chat_input("Ask a question about the rules:", accept_audio=bool(GROQ_API_KEY)))
if query:
    st.session_state.messages.append({"role": "user", "content": query, "spoken": was_spoken})

st.html("assets/listen.html", unsafe_allow_javascript=True)  # makes the Listen buttons work
st.html("assets/chat_scroll.html", unsafe_allow_javascript=True)  # lets the reader scroll up during an answer
chat_ui()
if voice_problem:
    st.warning(f"🎤 {voice_problem}")

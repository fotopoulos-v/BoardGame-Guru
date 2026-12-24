"""Voice questions: turns a microphone recording into text with Groq's Whisper model.

No Streamlit here. The recording is sent to Groq and not stored by the app.
"""

import io
import wave

import numpy as np
import requests

API_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
# The first is more accurate; the second takes over when it is used up or unavailable.
# Free limit: 100 recordings a day each, for the whole app.
MODELS = ("whisper-large-v3", "whisper-large-v3-turbo")
REQUESTS_PER_DAY = 100 * len(MODELS)
# Words Whisper is told to expect, so "meeples" isn't heard as "metals". Whisper reads at
# most 224 tokens of hint (about 800 letters), so keep the list to words it may mishear.
GAME_WORDS = (
    "setup, solo game, turn order, phase, upkeep, cards, deck, hand, discard pile, draw, draft, "
    "mulligan, tableau, dice, reroll, d6, tokens, meeple, pawn, miniatures, tiles, hex, board, "
    "worker placement, resources, mana, loot, melee, line of sight, initiative, cooldown, exhaust, "
    "trick, trump, meld, expansion, victory points, tiebreaker, scoring"
)
TIMEOUT = 30
MIN_SECONDS = 0.5
MAX_SECONDS = 60
MIN_LOUDNESS = 0.003  # of full scale, in the loudest part; Whisper invents words for silence


class VoiceError(Exception):
    """The recording can't be used; the message says why, in words for the user."""


def _check_recording(audio):
    """Refuse recordings that would waste a request: too short, too long or silent."""
    try:
        with wave.open(io.BytesIO(audio)) as recording:
            rate, width = recording.getframerate(), recording.getsampwidth()
            seconds = recording.getnframes() / rate
            samples = recording.readframes(recording.getnframes())
    except (wave.Error, EOFError, ZeroDivisionError) as e:
        raise VoiceError("The recording couldn't be read. Please try again or type your question.") from e
    if seconds < MIN_SECONDS:
        raise VoiceError("The recording is too short. Please record your question again.")
    if seconds > MAX_SECONDS:
        raise VoiceError(f"The recording is longer than {MAX_SECONDS} seconds. Please ask a shorter question.")
    if width == 2:  # 16-bit, what the browser recorder produces
        levels = np.frombuffer(samples, dtype="<i2").astype("float32") / 32768
        blocks = np.array_split(levels, max(int(seconds * 5), 1))  # fifths of a second
        if max(float(np.sqrt(np.mean(b ** 2))) for b in blocks) < MIN_LOUDNESS:
            raise VoiceError("No sound was recorded. Check your microphone, or type your question.")


def transcribe(api_key, audio, game="", on_request=None):
    """Return the text of a WAV recording in English, or raise VoiceError.

    The hint (the game's name and GAME_WORDS) makes Whisper expect a rules question.
    on_request is called once when Groq accepts a recording, to count it against the free limit.
    """
    _check_recording(audio)
    about = f" about {game}" if game else ""
    hint = f"Board game rules question{about}. Words: {GAME_WORDS}."
    for model in MODELS:
        try:
            response = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("question.wav", audio, "audio/wav")},
                data={"model": model, "language": "en", "temperature": "0", "prompt": hint},
                timeout=TIMEOUT,
            )
        except requests.RequestException as e:
            print(f"Transcription failed: {type(e).__name__}")
            raise VoiceError("Voice questions can't be reached right now. Please type your question.") from e
        if response.ok:
            break
        print(f"Transcription with {model} refused: HTTP {response.status_code}")
    if response.status_code == 429:
        raise VoiceError("The free limit for voice questions has been reached. "
                         "Please type your question, or try voice again later.")
    if not response.ok:
        raise VoiceError("Voice questions aren't working right now. Please type your question.")
    if on_request:
        on_request()
    text = response.json().get("text", "").strip()
    if not text or text == hint:
        raise VoiceError("No words were recognised. Please try again or type your question.")
    return text

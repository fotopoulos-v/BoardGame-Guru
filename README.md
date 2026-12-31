<p align="center">
  <img src="assets/images/guru_logo.png" alt="BoardGame Guru Logo" width="110"/>
</p>

<h1 align="center">BoardGame Guru</h1>


**Your AI rules master!**  
Upload your board game rulebooks and ask questions in plain English - BoardGame Guru reads your PDFs and explains the rules so you can focus on playing.  

🧠 Powered by advanced language models and embeddings for fast, accurate answers.

---

## 🚀 Try It Live

👉 **[Launch BoardGame Guru on Streamlit →](https://boardgame-guru.streamlit.app/)**  

If you enjoy it, consider showing your support - it helps keep the Guru online and improving!  
☕ **[Buy Me a Coffee](https://buymeacoffee.com/vasileios)**  

---


## 💡 Features

✅ Pick your game from a library of ready-to-use rulebooks, or upload your own PDFs  
✅ Ask questions in natural English — no keywords needed  
✅ Ask by voice with the microphone button (speech recognition by Groq Whisper)  
✅ Listen to the answers, read aloud by your browser's own voice  
✅ Follow-up questions keep the context of the conversation  
✅ Answers stream in as they are written  
✅ AI retrieves relevant passages using semantic search (FAISS + embeddings)  
✅ Clean, modern interface built with Streamlit  
✅ Free to use — no login required  

> 📘 Currently English only: rulebooks and questions should be in English.

---

## 🧩 How It Works

<p align="justify">
BoardGame Guru is built on a <b>RAG (Retrieval-Augmented Generation)</b> architecture -
a technique that uses retrieved information from your uploaded PDFs to augment the prompt
of a large language model before generating an answer.</p>

Here’s what happens behind the scenes:

1. **Upload** one or more PDF rulebooks.  
2. **BoardGame Guru** extracts text and splits it into chunks.  
3. Each chunk is **embedded** using the `all-MiniLM-L6-v2` model.  
4. A **FAISS vector database** stores these embeddings for efficient similarity search.  
5. When you ask a question, the top matching passages are retrieved and sent to **GPT-6 Luna (OpenAI)**. If it can't answer, Groq (`openai/gpt-oss-120b`) and then Gemini step in.  
6. The model answers **only** using the content from your uploaded PDFs.

---

## 🧠 Models Used

| Purpose | Model | Library |
|----------|--------|----------|
| Embeddings | `all-MiniLM-L6-v2` | `sentence-transformers` |
| Voice questions | `whisper-large-v3`, then `whisper-large-v3-turbo` (100 recordings a day each on Groq's free plan) | Groq API |
| Chat / Reasoning | `gpt-6-luna`, then `openai/gpt-oss-120b`, then `gemini-3.5-flash-lite` | OpenAI, Groq and Gemini APIs |
| Vector Indexing | FAISS | `faiss-cpu` |

---

## 🛠️ Tech Stack

| Component | Library |
|------------|----------|
| Web app | [Streamlit](https://streamlit.io/) |
| PDF reading | [PyPDF](https://pypi.org/project/pypdf/) |
| Embeddings | [SentenceTransformers](https://www.sbert.net/) |
| Vector search | [FAISS](https://github.com/facebookresearch/faiss) |
| Data handling | NumPy |
| HTTP requests | Requests |



---

## 🗄️ Database setup (for maintainers)

The app stores daily token usage, and in later versions the rulebook library, in a Neon Postgres database. Add its connection string to `.streamlit/secrets.toml` (and to the Streamlit Cloud secrets):

```toml
[neon]
url = "postgresql://..."
```

Then, from the repository root:

```bash
python scripts/setup_db.py          # create or update the tables (safe to re-run)
python scripts/load_bgg_games.py    # copy the BGG game list from BoardGame Scout's database
```

`load_bgg_games.py` reads `../BoardGame-Scout-APP/boardgames.db` by default; use `--download` to fetch Scout's latest GitHub release instead. Without a database the app still works, but the usage counter is hidden.

### Daily usage counters

The sidebar counts Groq **tokens** (free limit 200,000 per day) and Gemini **requests**. Google shows a project's free request limit only in [AI Studio](https://aistudio.google.com/rate-limit), so copy the "requests per day" (RPD) number for your model from there. Without it the app shows a plain count:

```toml
[gemini]
api_key = "..."
daily_requests = 20   # example: use your own number
```

**Voice** recordings have their own counter: 200 a day, 100 for each of the two Whisper models. Groq refills this limit gradually during the day, so the counter shows how much voice is used rather than exactly what is left.

The app counts only its own questions, so use of the same Google project elsewhere is not included.

### Library admin page

Open the app with `?admin` at the end of its address (for example `https://boardgame-guru.streamlit.app/?admin`). It asks for the password set in the secrets:

```toml
[admin]
password = "a-long-random-password"
```

There you can add a rulebook (pick the BGG game, set its type, edition and official link, upload the PDF), and edit, retire or delete documents. A PDF is processed once when added; only its text, chunks and embeddings are stored, never the file itself.

Every document needs a source link, which users get instead of the PDF. Use the publisher's page when it is online. If the publisher has closed, use the game's BGG Files page or a Wayback Machine (web.archive.org) snapshot of the publisher's page. The app labels BoardGameGeek and archived links automatically. Leave the link empty only if no public copy exists anywhere: users then get the game's BGG page, and the admin list marks the document with ⚠️.

### Rulebooks suggested by users

When users upload their own PDF, they can tick a box to suggest it for the library. They pick the BGG game and must give a source link. Suggestions wait in the **Pending** view of the admin page, where you can open the PDF, correct the details, and approve or reject it. Nothing appears in the library before you approve it.

The PDF is stored only while it waits. Scanned, non-English and already known PDFs are refused. For a PDF over 100 MB or 150 pages, or when the waiting PDFs already take 300 MB, only the details and link are saved, and you add the file when approving. At most 15 suggestions can wait at a time, and 3 can be sent per visit. The limits are at the top of `guru_submissions.py`.

To get a Telegram message for each suggestion, create a bot with @BotFather, send it any message, and add its token and your chat id to the secrets. Without them suggestions still arrive on the admin page:

```toml
[telegram]
bot_token = "..."
chat_id = "..."
```

### Removal requests

Publishers and authors can use the "Request removal" link on the start page. Requests appear in the **Removals** view of the admin page, with a Telegram alert that leaves out the email address and the reason. Nothing is removed automatically. Marking a request as handled deletes it, including the email address. This needs the `removal_requests` table: run `python scripts/setup_db.py` once.

### Activity

The **Activity** view of the admin page shows what visitors use: visits, opened games, questions, models, and searches that found no game. It needs the `activity` table: run `python scripts/setup_db.py` once.

A visit is a random number; no names, emails or IP addresses are saved. Questions about library games are saved with no time limit, and a line above the chat says so. You can delete the text of any question. For a visitor's own PDF only the fact that it was used is saved, not the question or the file name. Answers are not saved.

Your own use isn't counted if you open the app with `?uncounted` at the end of its address (the "Back to the app" link on the admin page does this). The app on your computer isn't counted either, unless you set `GURU_COUNT_LOCAL=1` to test it.

### Adding many rulebooks at once

For batches, put the PDFs in `rulebooks_inbox/` (not kept in git) and run, from the repository root:

```bash
python scripts/import_rulebooks.py prepare   # adds a manifest.csv row per new PDF, guessing the BGG game from the file name
python scripts/import_rulebooks.py check     # checks every row and reports; changes nothing
python scripts/import_rulebooks.py import    # adds the rows that pass to the library
```

Edit `rulebooks_inbox/manifest.csv` between `prepare` and `check`: fix the BGG ids, document types, titles and source links. The check refuses unreadable (scanned) PDFs, PDFs already in the library, bad links and PDFs that don't look English. Imported PDFs and their rows move to `rulebooks_inbox/imported/`. It runs on your computer, with the database URL from `.streamlit/secrets.toml`, and processes PDFs exactly as the admin page does.

# YouTube & Website Summarizer (Mini Project)

A Streamlit web application built with **LangChain** that extracts transcripts from **YouTube** videos or text from **website** URLs and generates structured summaries using **Hugging Face** (`HuggingFaceEndpoint`) or **Groq** (`ChatGroq`).

## Features

- **YouTube & Website Support:** Automatically detects YouTube URLs (`youtube.com` / `youtu.be`) via `YoutubeLoader` and standard web pages via `WebBaseLoader`.
- **Dual LLM Provider Support:** Switch between **Hugging Face** (`mistralai/Mistral-7B-Instruct-v0.3`, `Qwen/Qwen2.5-7B-Instruct`, `HuggingFaceH4/zephyr-7b-beta`, or custom repo ID) and **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, or custom model ID).
- **Long Content Handling:** Uses single-pass summarization for shorter content and automatic chunking with map-reduce for longer transcripts or articles.
- **Customizable Output:** Choose summary style (`Concise Paragraph`, `Bullet Points`, `Executive Summary`), word limit (`100`–`500` words), and temperature.
- **Export & Preview:** Download the generated summary as `summary.md` and preview extracted source text.

## Folder Structure

```text
youtube-website-summarizer/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── .gitignore           # Git ignore rules
└── README.md            # Project documentation
```

## Setup Instructions

### 1. Create and activate a virtual environment
```powershell
cd youtube-website-summarizer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Python dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure API key(s)
You can enter your API key directly in the app sidebar, or store it in `.env`:

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and add your **Hugging Face** token and/or **Groq** API key:
   ```env
   HUGGINGFACEHUB_API_TOKEN=hf_your_actual_token
   GROQ_API_KEY=gsk_your_actual_key
   ```

### 4. Run the Streamlit App
```powershell
streamlit run app.py
```

Then paste any YouTube video URL (with captions enabled) or website article URL and click **Summarize Content**.

import os
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
import validators
from dotenv import load_dotenv

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
# Set USER_AGENT before importing WebBaseLoader to avoid warning logs.
os.environ.setdefault("USER_AGENT", DEFAULT_USER_AGENT)

from langchain_community.document_loaders import WebBaseLoader, YoutubeLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpoint
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (
    AgeRestricted,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)


# -----------------------------
# Configuration & Constants
# -----------------------------
APP_DIR = Path(__file__).parent
load_dotenv(APP_DIR / ".env", override=True)

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

HF_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen2.5-7B-Instruct",
    "HuggingFaceH4/zephyr-7b-beta",
    "Custom model repo ID...",
]

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "Custom model ID...",
]

PROVIDER_CONFIG = {
    "Hugging Face": {
        "env_vars": ("HUGGINGFACEHUB_API_TOKEN", "HF_TOKEN"),
        "placeholder": "your_huggingface_api_token_here",
        "key_label": "Hugging Face API Token",
        "key_help": "Loaded from HUGGINGFACEHUB_API_TOKEN or HF_TOKEN in .env if set.",
        "model_label": "Hugging Face Model",
        "models": HF_MODELS,
    },
    "Groq": {
        "env_vars": ("GROQ_API_KEY",),
        "placeholder": "your_groq_api_key_here",
        "key_label": "Groq API Key",
        "key_help": "Loaded from GROQ_API_KEY in .env if set.",
        "model_label": "Groq Model",
        "models": GROQ_MODELS,
    },
}

STYLE_INSTRUCTIONS = {
    "Concise Paragraph": "Write a clear, well-structured summary in paragraph form.",
    "Bullet Points": "Present the key takeaways as clear, concise bullet points.",
    "Executive Summary": (
        "Provide a brief overview followed by key highlights and main conclusions."
    ),
}

LANGUAGE_INSTRUCTIONS = {
    "English": "Write the summary in clear English.",
    "Hindi": "Write the summary in clear Hindi.",
    "Same as source": "Write the summary in the same language as the source content.",
}

MAX_SINGLE_PASS_CHARS = 12000
CHUNK_SIZE = 4000
CHUNK_OVERLAP = 200
PREFERRED_YOUTUBE_LANGUAGES = ["en", "en-US", "en-GB", "en-IN", "hi", "hi-IN"]


# -----------------------------
# Helper Functions
# -----------------------------
def is_valid_http_url(url: str) -> bool:
    """Return True if url is a syntactically valid HTTP or HTTPS URL."""
    if not url or not validators.url(url):
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_youtube_url(url: str) -> bool:
    """Return True if the URL host belongs to YouTube."""
    host = urlparse(url.strip()).netloc.lower()
    return host in YOUTUBE_HOSTS or host.endswith(".youtube.com")


def _snippets_to_text(fetched_transcript) -> str:
    """Join non-empty text snippets from a fetched YouTube transcript."""
    snippets = getattr(fetched_transcript, "snippets", fetched_transcript)
    parts = []
    for snippet in snippets:
        raw_text = snippet.text if hasattr(snippet, "text") else snippet.get("text", "")
        cleaned = raw_text.strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def load_youtube_documents(url: str, summary_language: str = "English") -> list[Document]:
    """Load preferred YouTube captions, falling back to any available transcript language."""
    video_id = YoutubeLoader.extract_video_id(url)
    ytt_api = YouTubeTranscriptApi()

    try:
        transcript_list = ytt_api.list(video_id)
    except TranscriptsDisabled as exc:
        raise ValueError("Transcripts are disabled for this YouTube video.") from exc
    except VideoUnavailable as exc:
        raise ValueError("This YouTube video is unavailable or private.") from exc
    except AgeRestricted as exc:
        raise ValueError("This YouTube video is age-restricted and cannot be read.") from exc

    try:
        transcript = transcript_list.find_transcript(PREFERRED_YOUTUBE_LANGUAGES)
    except NoTranscriptFound:
        # Fall back to the first available manual or auto-generated transcript (e.g. 'pa').
        transcript = next(iter(transcript_list), None)
        if transcript is None:
            raise ValueError("No transcripts are available for this YouTube video.")

    source_language = transcript.language
    source_language_code = transcript.language_code

    if (
        summary_language == "English"
        and not source_language_code.startswith("en")
        and transcript.is_translatable
    ):
        translatable_codes = {
            lang.language_code for lang in transcript.translation_languages
        }
        if "en" in translatable_codes:
            try:
                transcript = transcript.translate("en")
            except Exception:
                pass

    text = _snippets_to_text(transcript.fetch())
    if not text:
        return []

    metadata = {
        "source": video_id,
        "language": source_language,
        "language_code": source_language_code,
        "is_generated": transcript.is_generated,
    }
    return [Document(page_content=text, metadata=metadata)]


def load_url_documents(
    url: str,
    verify_ssl: bool = True,
    summary_language: str = "English",
) -> tuple[list[Document], str]:
    """Load documents from a YouTube video transcript or a website URL."""
    clean_url = url.strip()

    if is_youtube_url(clean_url):
        return load_youtube_documents(clean_url, summary_language=summary_language), "YouTube"

    loader = WebBaseLoader(
        web_paths=[clean_url],
        header_template={"User-Agent": DEFAULT_USER_AGENT},
        verify_ssl=verify_ssl,
        raise_for_status=True,
        bs_get_text_kwargs={"separator": "\n", "strip": True},
    )
    docs = loader.load()
    return docs, "Website"


def build_llm(
    provider: str,
    model_name: str,
    api_key: str,
    temperature: float,
    word_limit: int,
):
    """Instantiate the selected LLM provider with validated parameters."""
    if provider == "Hugging Face":
        # Allocate enough tokens for the requested summary length (roughly 2 tokens/word).
        max_new_tokens = max(256, word_limit * 2)
        return HuggingFaceEndpoint(
            repo_id=model_name,
            huggingfacehub_api_token=api_key,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )

    if provider == "Groq":
        return ChatGroq(
            model=model_name,
            groq_api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported provider: {provider}")


def combine_document_text(docs: list[Document]) -> str:
    """Join non-empty document pages and validate extracted text exists."""
    parts = [doc.page_content.strip() for doc in docs if doc.page_content and doc.page_content.strip()]
    full_text = "\n\n".join(parts)
    if not full_text:
        raise ValueError(
            "No readable text or transcript could be extracted from this URL."
        )
    return full_text


def summarize_text(
    text: str,
    llm,
    word_limit: int,
    style: str,
    summary_language: str = "English",
) -> str:
    """Summarize text using a single pass for short inputs or map-reduce for long inputs."""
    style_guide = STYLE_INSTRUCTIONS[style]
    language_guide = LANGUAGE_INSTRUCTIONS[summary_language]
    parser = StrOutputParser()

    if len(text) <= MAX_SINGLE_PASS_CHARS:
        prompt = PromptTemplate.from_template(
            "Provide a summary of the following content in about {word_limit} words.\n"
            "{style_guide}\n"
            "{language_guide}\n\n"
            "Content:\n{text}"
        )
        chain = prompt | llm | parser
        return chain.invoke(
            {
                "text": text,
                "word_limit": word_limit,
                "style_guide": style_guide,
                "language_guide": language_guide,
            }
        ).strip()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)

    map_prompt = PromptTemplate.from_template(
        "Summarize the key points from this section clearly and accurately.\n"
        "{language_guide}\n\n"
        "{text}"
    )
    map_chain = map_prompt | llm | parser
    chunk_summaries = map_chain.batch(
        [{"text": chunk, "language_guide": language_guide} for chunk in chunks]
    )

    combine_prompt = PromptTemplate.from_template(
        "Combine the following section summaries into a cohesive final summary "
        "in about {word_limit} words.\n"
        "{style_guide}\n"
        "{language_guide}\n\n"
        "Section Summaries:\n{text}"
    )
    combine_chain = combine_prompt | llm | parser
    combined_input = "\n\n".join(chunk_summaries)
    return combine_chain.invoke(
        {
            "text": combined_input,
            "word_limit": word_limit,
            "style_guide": style_guide,
            "language_guide": language_guide,
        }
    ).strip()


# -----------------------------
# Streamlit UI
# -----------------------------
def main() -> None:
    """Render the Streamlit interface for YouTube and website summarization."""
    st.set_page_config(
        page_title="LangChain: Summarize YouTube or Website",
        page_icon="🦜",
        layout="centered",
    )

    st.title("🦜 LangChain: YouTube & Website Summarizer")
    st.caption("Summarize any YouTube video transcript or web article using LangChain.")

    with st.sidebar:
        st.header("Configuration")

        provider = st.radio(
            "LLM Provider",
            options=["Hugging Face", "Groq"],
            index=0,
        )

        cfg = PROVIDER_CONFIG[provider]
        env_key = next((os.getenv(var, "") for var in cfg["env_vars"] if os.getenv(var)), "")
        placeholder_key = cfg["placeholder"]
        api_key = st.text_input(
            cfg["key_label"],
            value=env_key,
            type="password",
            help=cfg["key_help"],
        )
        selected_model = st.selectbox(cfg["model_label"], options=cfg["models"], index=0)
        if selected_model.startswith("Custom "):
            model_name = st.text_input(
                "Custom Model ID",
                value=cfg["models"][0],
            ).strip()
        else:
            model_name = selected_model

        st.divider()
        summary_style = st.selectbox(
            "Summary Style",
            options=list(STYLE_INSTRUCTIONS.keys()),
            index=0,
        )
        summary_language = st.selectbox(
            "Summary Language",
            options=list(LANGUAGE_INSTRUCTIONS.keys()),
            index=0,
        )
        word_limit = st.slider(
            "Target Length (words)",
            min_value=100,
            max_value=500,
            value=300,
            step=50,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
        )
        disable_ssl = st.checkbox(
            "Disable SSL verification (websites)",
            value=False,
            help="Enable only for websites with self-signed or expired SSL certificates.",
        )

    cleaned_key = api_key.strip()
    if not cleaned_key or cleaned_key == placeholder_key:
        st.info(
            f"Please enter your **{provider} API Key** in the sidebar "
            "or configure it in `.env` (see `.env.example`)."
        )
        st.stop()

    if not model_name:
        st.warning("Please enter a valid model name.")
        st.stop()

    url_input = st.text_input(
        "YouTube or Website URL",
        placeholder="https://www.youtube.com/watch?v=... or https://example.com/article",
    ).strip()

    if st.button("Summarize Content", type="primary"):
        if not url_input:
            st.error("Please enter a URL to get started.")
            return

        if not is_valid_http_url(url_input):
            st.error("Please enter a valid HTTP or HTTPS URL (YouTube or Website).")
            return

        try:
            with st.spinner("Fetching content and generating summary..."):
                docs, source_type = load_url_documents(
                    url_input,
                    verify_ssl=not disable_ssl,
                    summary_language=summary_language,
                )
                extracted_text = combine_document_text(docs)
                llm = build_llm(
                    provider=provider,
                    model_name=model_name,
                    api_key=cleaned_key,
                    temperature=temperature,
                    word_limit=word_limit,
                )
                summary = summarize_text(
                    text=extracted_text,
                    llm=llm,
                    word_limit=word_limit,
                    style=summary_style,
                    summary_language=summary_language,
                )

            col1, col2, col3 = st.columns(3)
            col1.metric("Source", source_type)
            col2.metric("Extracted Words", f"{len(extracted_text.split()):,}")
            col3.metric("Summary Words", f"{len(summary.split()):,}")

            transcript_language = docs[0].metadata.get("language") if docs else None
            if source_type == "YouTube" and transcript_language:
                st.caption(f"Transcript language: {transcript_language}")

            st.subheader("Summary")
            st.success(summary)

            st.download_button(
                label="Download Summary (.md)",
                data=f"# Summary\n\n**Source:** {url_input}\n\n{summary}\n",
                file_name="summary.md",
                mime="text/markdown",
            )

            with st.expander("Preview Extracted Content"):
                preview = extracted_text[:2000]
                if len(extracted_text) > 2000:
                    preview += "\n\n... [truncated]"
                st.text(preview)

        except Exception as exc:
            st.error(f"Failed to summarize the URL: {exc}")
            with st.expander("Technical Details"):
                st.exception(exc)


if __name__ == "__main__":
    main()

import os
import tempfile
from typing import Union

import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Load environment variables from .env file
load_dotenv()

# API keys and endpoints
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_BASE_URL = "https://api.groq.com/openai/v1"

CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
CEREBRAS_API_BASE_URL = "https://api.cerebras.ai/v1"
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "llama3.1-70b")

# Telegram bot token
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Constants
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25MB in bytes
MAX_MESSAGE_LENGTH = 4096


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send a welcome message when the command /start is issued."""
    await update.message.reply_text(
        "Welcome! Send me a voice message or an audio file (up to 25MB), and I'll transcribe, improve, and summarize it for you."
    )


def split_message(message: str, max_length: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """Split a message into chunks that fit within Telegram's message length limit."""
    return [message[i : i + max_length] for i in range(0, len(message), max_length)]


def transcribe_audio(file_path: str) -> str:
    """Transcribe the audio file using Groq's API via direct HTTP requests."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set in the .env file")

    with open(file_path, "rb") as file:
        files = {"file": (os.path.basename(file_path), file, "application/octet-stream")}
        data = {
            "model": "whisper-large-v3",
            "response_format": "text",
            "temperature": "0",
        }

        response = requests.post(
            f"{GROQ_API_BASE_URL}/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files=files,
            data=data,
            timeout=300,
        )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "application/json" in content_type:
        return response.json().get("text", "").strip()
    return response.text.strip()


def cerebras_chat_completion(prompt: str, temperature: float) -> str:
    """Call the Cerebras chat completion API with the provided prompt."""
    if not CEREBRAS_API_KEY:
        raise ValueError("CEREBRAS_API_KEY is not set in the .env file")

    payload = {
        "model": CEREBRAS_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that writes polished, well-structured "
                    "responses while preserving the speaker's intent."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }

    response = requests.post(
        f"{CEREBRAS_API_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {CEREBRAS_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    response.raise_for_status()

    data = response.json()
    choices = data.get("choices", [])
    if not choices:
        raise ValueError("No choices returned from Cerebras API")

    message = choices[0].get("message", {})
    content = message.get("content", "").strip()
    if not content:
        raise ValueError("Empty response content from Cerebras API")
    return content


def improve_transcription(transcription: str) -> str:
    """Improve the transcription using Cerebras' language model."""
    prompt = f"""
    Task: Improve the following transcription
    Instructions:
    1. Fix any grammatical or spelling errors
    2. Improve readability and coherence
    3. Maintain the original meaning and context
    4. Use appropriate punctuation and formatting
    5. Only return the improved text without any additional comments

    Original transcription:
    {transcription}

    Improved transcription:
    """

    return cerebras_chat_completion(prompt, temperature=0.3)


def generate_summary(transcription: str) -> str:
    """Generate a summary of the transcription using Cerebras' language model."""
    prompt = f"""
    Task: Summarize the following transcription
    Instructions:
    1. Provide a concise summary of the main points
    2. Use bullet points for clarity
    3. Write from the perspective of the transcript
    4. Capture the key ideas and any important details
    5. Ensure the summary is coherent and easy to understand
    6. Use the same language that is used in the transcript (english, german, spanish, ...).
    7. ONLY RETURN THE SUMMARY.
    
    Transcription:
    {transcription}

    Summary:
    """

    return cerebras_chat_completion(prompt, temperature=0.5)


async def process_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Process the incoming audio file or voice message."""
    file: Union[None, "telegram.File"] = None
    file_extension = ""

    if update.message.voice:
        file = await update.message.voice.get_file()
        file_extension = ".ogg"
    elif update.message.audio:
        file = await update.message.audio.get_file()
        file_extension = os.path.splitext(update.message.audio.file_name)[1]

    if not file:
        await update.message.reply_text("Please send a voice message or an audio file.")
        return

    if file.file_size > MAX_FILE_SIZE:
        await update.message.reply_text(
            "The file is too large. Please send an audio file up to 25MB."
        )
        return

    with tempfile.NamedTemporaryFile(suffix=file_extension, delete=False) as temp_file:
        await file.download_to_drive(custom_path=temp_file.name)
        temp_file_path = temp_file.name

    try:
        await update.message.reply_text(
            "Processing your audio. This may take a moment..."
        )

        original_transcription = transcribe_audio(temp_file_path)
        improved_transcription = improve_transcription(original_transcription)

        for part in split_message(improved_transcription):
            await update.message.reply_text(part, do_quote=True)

        summary = generate_summary(improved_transcription)
        for part in split_message(summary):
            await update.message.reply_text(part, do_quote=True)

    except Exception as e:
        await update.message.reply_text(f"An error occurred: {str(e)}")

    finally:
        os.unlink(temp_file_path)


def main() -> None:
    """Set up and run the bot."""
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN is not set in the .env file")
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set in the .env file")
    if not CEREBRAS_API_KEY:
        raise ValueError("CEREBRAS_API_KEY is not set in the .env file")

    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(
        MessageHandler(filters.VOICE | filters.AUDIO, process_audio)
    )

    application.run_polling()


if __name__ == "__main__":
    main()

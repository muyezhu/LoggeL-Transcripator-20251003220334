import os
import tempfile
import requests
from typing import Union
from telegram import Update
import telegram
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys and endpoints
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# API Endpoints
GROQ_API_BASE = "https://api.groq.com/openai/v1"
GROQ_MODEL = "whisper-large-v3"
CEREBRAS_API_BASE = "https://api.cerebras.ai/v1"
CEREBRAS_MODEL = "llama-4-scout-17b-16e-instruct"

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
    """Transcribe the audio file using Groq's API directly."""
    url = f"{GROQ_API_BASE}/audio/transcriptions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}"
    }
    
    with open(file_path, "rb") as audio_file:
        files = {
            "file": (os.path.basename(file_path), audio_file, "application/octet-stream")
        }
        data = {
            "model": GROQ_MODEL,
            "response_format": "text",
            "temperature": "0.0"
        }
        
        response = requests.post(url, headers=headers, files=files, data=data)
        response.raise_for_status()
        
        return response.text


def call_cerebras_api(prompt: str, temperature: float = 0.3) -> str:
    """Make a chat completion request to Cerebras API."""
    url = f"{CEREBRAS_API_BASE}/chat/completions"
    headers = {
        "Authorization": f"Bearer {CEREBRAS_API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": CEREBRAS_MODEL,  # Cerebras uses Llama models
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 2048
    }
    
    response = requests.post(url, headers=headers, json=data)
    response.raise_for_status()
    
    result = response.json()
    return result["choices"][0]["message"]["content"]


def improve_transcription(transcription: str) -> str:
    """Improve the transcription using Cerebras API."""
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

    return call_cerebras_api(prompt, temperature=0.3)


def generate_summary(transcription: str) -> str:
    """Generate a summary of the transcription using Cerebras API."""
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

    return call_cerebras_api(prompt, temperature=0.5)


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
    
    temp_file_path = None
    try:
        # Protect the temp file creation inside of the try block.
        with tempfile.NamedTemporaryFile(suffix=file_extension, delete=False) as temp_file:
            await file.download_to_drive(custom_path=temp_file.name)
            temp_file_path = temp_file.name

        await update.message.reply_text(
            "Processing your audio. This may take a moment..."
        )
        await context.bot.send_chat_action(chat_id=update.message.chat_id, action=ChatAction.TYPING)

        original_transcription = transcribe_audio(temp_file_path)
        improved_transcription = improve_transcription(original_transcription)

        for part in split_message(f"**Improved Transcription:**\n\n{improved_transcription}"):
            await update.message.reply_text(part, do_quote=True)

        summary = generate_summary(improved_transcription)
        for part in split_message(f"**Summary:** \n\n{summary}"):
            await update.message.reply_text(part, do_quote=True)

    except requests.HTTPError as e:
        await update.message.reply_text(f"Sorry, there was an issue with an external service. Please try again later. Code: {e.response.status_code}. Message: {e.response.text}")
    except Exception as e: 
        await update.message.reply_text(f"An unexpected error occurred. Please try again. Error: {str(e)}")
    finally:
        # cleanup after the attempt. Ensures that os.unlink doesn't run if the temp_file_path never was created.
        if temp_file_path and os.path.exists(temp_file_path):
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

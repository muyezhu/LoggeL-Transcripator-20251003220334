import os
import unittest
import tempfile
import requests
from unittest.mock import patch, MagicMock, AsyncMock, call, mock_open, Mock

# Before we can import main, we need to set the environment variables it expects.
# We'll use dummy values for the purpose of testing.
os.environ["GROQ_API_KEY"] = "test_groq_key"
os.environ["CEREBRAS_API_KEY"] = "test_cerebras_key"
os.environ["TELEGRAM_BOT_TOKEN"] = "test_telegram_token"

import main


class TestBotFunctions(unittest.TestCase):
    """Tests for synchronous utility functions."""

    def test_split_message_short(self):
        """Test splitting a message shorter than the max length."""
        message = "This is a short message."
        result = main.split_message(message, 100)
        self.assertEqual(result, ["This is a short message."])

    def test_split_message_long(self):
        """Test splitting a message longer than the max length."""
        message = "a" * 15
        result = main.split_message(message, 10)
        self.assertEqual(result, ["a" * 10, "a" * 5])

    def test_split_message_exact_multiple(self):
        """Test splitting a message that is an exact multiple of the max length."""
        message = "a" * 20
        result = main.split_message(message, 10)
        self.assertEqual(result, ["a" * 10, "a" * 10])

    def test_split_message_empty(self):
        """Test splitting an empty message."""
        message = ""
        result = main.split_message(message, 100)
        self.assertEqual(result, [])

    @patch("requests.post")
    @patch('builtins.open', new_callable=mock_open, read_data=b"dummy audio data")
    def test_transcribe_audio_success(self, mock_file_open, mock_post):
        """Test successful audio transcription."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "This is a test transcription."
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=True) as temp_file:
            result = main.transcribe_audio(temp_file.name)
            self.assertEqual(result, "This is a test transcription.")
            mock_post.assert_called_once()

    @patch("requests.post")
    @patch('builtins.open', new_callable=mock_open, read_data=b"dummy audio data")
    def test_transcribe_audio_http_error(self, mock_file_open, mock_post):
        """Test audio transcription with an HTTP error."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = requests.HTTPError
        mock_post.return_value = mock_response

        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=True) as temp_file:
            with self.assertRaises(requests.HTTPError):
                main.transcribe_audio(temp_file.name)

    def test_transcribe_audio_file_not_found(self):
        """Test audio transcription with a non-existent file."""
        with self.assertRaises(FileNotFoundError):
            main.transcribe_audio("non_existent_file.mp3")

    @patch("requests.post")
    def test_call_cerebras_api_success(self, mock_post):
        """Test successful call to Cerebras API."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Test response."}}]
        }
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        result = main.call_cerebras_api("Test prompt")
        self.assertEqual(result, "Test response.")

    @patch("requests.post")
    def test_call_cerebras_api_http_error(self, mock_post):
        """Test Cerebras API call with an HTTP error."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = requests.HTTPError
        mock_post.return_value = mock_response

        with self.assertRaises(requests.HTTPError):
            main.call_cerebras_api("Test prompt")

    @patch("main.call_cerebras_api")
    def test_improve_transcription(self, mock_call_cerebras):
        """Test the improve_transcription function."""
        mock_call_cerebras.return_value = "Improved text."
        transcription = "original text"
        result = main.improve_transcription(transcription)

        self.assertEqual(result, "Improved text.")
        # Check that the correct prompt was passed
        self.assertIn(transcription, mock_call_cerebras.call_args[0][0])
        self.assertIn("Improve the following transcription", mock_call_cerebras.call_args[0][0])
        # Check that the correct temperature was used
        self.assertEqual(mock_call_cerebras.call_args[1]['temperature'], 0.3)

    @patch("main.call_cerebras_api")
    def test_generate_summary(self, mock_call_cerebras):
        """Test the generate_summary function."""
        mock_call_cerebras.return_value = "Summary text."
        transcription = "long text to summarize"
        result = main.generate_summary(transcription)

        self.assertEqual(result, "Summary text.")
        # Check that the correct prompt was passed
        self.assertIn(transcription, mock_call_cerebras.call_args[0][0])
        self.assertIn("Summarize the following transcription", mock_call_cerebras.call_args[0][0])
        # Check that the correct temperature was used
        self.assertEqual(mock_call_cerebras.call_args[1]['temperature'], 0.5)


class TestBotAsyncHandlers(unittest.IsolatedAsyncioTestCase):
    """Tests for asynchronous Telegram handlers."""

    async def test_start_command(self):
        """Test the /start command handler."""
        update = MagicMock()
        update.message = AsyncMock()
        context = AsyncMock()

        await main.start(update, context)

        update.message.reply_text.assert_awaited_once_with(
            "Welcome! Send me a voice message or an audio file (up to 25MB), and I'll transcribe, improve, and summarize it for you."
        )

    @patch("main.os.unlink")
    @patch("main.os.path.exists")
    @patch("main.tempfile.NamedTemporaryFile")
    @patch("main.generate_summary")
    @patch("main.improve_transcription")
    @patch("main.transcribe_audio")
    async def test_process_audio_voice_happy_path(
        self, mock_transcribe, mock_improve, mock_summary, mock_tempfile, mock_exists, mock_unlink
    ):
        """Test the full, successful processing of a voice message."""
        # --- Setup Mocks ---
        # Mock API calls
        mock_transcribe.return_value = "original"
        mock_improve.return_value = "improved"
        mock_summary.return_value = "summary"

        # Mock temp file creation
        mock_file_object = MagicMock()
        mock_file_object.name = "fake_temp_file.ogg"
        mock_tempfile.return_value.__enter__.return_value = mock_file_object
        mock_exists.return_value = True

        # Mock Telegram objects
        update = MagicMock()
        context = AsyncMock()

        mock_telegram_file_return = MagicMock()
        mock_telegram_file_return.file_size = 1000
        mock_telegram_file_return.download_to_drive = AsyncMock()
        
        update.message.voice.get_file = AsyncMock(return_value=mock_telegram_file_return)
        update.message.audio = None # Ensure it's treated as a voice message
        update.message.reply_text = AsyncMock()
        # --- Run Function ---
        await main.process_audio(update, context)

        # --- Assertions ---
        # Check initial messages
        update.message.reply_text.assert_any_await("Processing your audio. This may take a moment...")
        context.bot.send_chat_action.assert_awaited_once()

        # Check API calls
        mock_transcribe.assert_called_once_with("fake_temp_file.ogg")
        mock_improve.assert_called_once_with("original")
        mock_summary.assert_called_once_with("improved")

        # Check final reply messages
        expected_calls = [
            call("Processing your audio. This may take a moment..."),
            call("**Improved Transcription:**\n\nimproved", do_quote=True),
            call("**Summary:** \n\nsummary", do_quote=True),
        ]
        update.message.reply_text.assert_has_calls(expected_calls, any_order=False)
        
        # Check cleanup
        mock_exists.assert_called_once_with("fake_temp_file.ogg")
        mock_unlink.assert_called_once_with("fake_temp_file.ogg")

    async def test_process_audio_no_file(self):
        """Test processing when no voice or audio message is present."""
        update = MagicMock()
        update.message.voice = None
        update.message.audio = None
        update.message.reply_text = AsyncMock()
        context = AsyncMock()
        
        await main.process_audio(update, context)
        
        update.message.reply_text.assert_awaited_once_with("Please send a voice message or an audio file.")

    async def test_process_audio_file_too_large(self):
        """Test processing when the audio file exceeds the size limit."""
        update = MagicMock()
        context = AsyncMock()

        mock_telegram_file_return = MagicMock()
        mock_telegram_file_return.file_size = main.MAX_FILE_SIZE + 1
        
        update.message.voice = None
        update.message.audio.get_file = AsyncMock(return_value=mock_telegram_file_return)
        update.message.reply_text = AsyncMock()

        await main.process_audio(update, context)

        update.message.reply_text.assert_awaited_once_with(
            "The file is too large. Please send an audio file up to 25MB."
        )

    @patch("main.os.unlink")
    @patch("main.os.path.exists")
    @patch("main.tempfile.NamedTemporaryFile")
    @patch("main.transcribe_audio")
    async def test_process_audio_http_error(self, mock_transcribe, mock_tempfile, mock_exists, mock_unlink):
        """Test processing when an external API call fails with HTTPError."""
        # --- Setup Mocks ---
        # Mock API failure
        mock_response = MagicMock(status_code=500, text="Server Error")
        http_error = requests.HTTPError(response=mock_response)
        mock_transcribe.side_effect = http_error

        # Mock temp file
        mock_file_object = MagicMock()
        mock_file_object.name = "fake_temp_file.ogg"
        mock_tempfile.return_value.__enter__.return_value = mock_file_object
        mock_exists.return_value = True

        # Mock Telegram objects
        update = MagicMock()
        context = AsyncMock()
        mock_telegram_file = MagicMock()
        mock_telegram_file.file_size = 1000
        mock_telegram_file.download_to_drive = AsyncMock()

        update.message.voice.get_file = AsyncMock(return_value=mock_telegram_file)
        update.message.audio = None
        update.message.reply_text = AsyncMock()
        
        # --- Run Function ---
        await main.process_audio(update, context)

        # --- Assertions ---
        # Check that the correct error message was sent
        update.message.reply_text.assert_awaited_with(
            "Sorry, there was an issue with an external service. Please try again later. Code: 500. Message: Server Error"
        )
        
        # Check that cleanup still occurred
        mock_unlink.assert_called_once_with("fake_temp_file.ogg")


if __name__ == "__main__":
    unittest.main()

import logging
import os
from functools import partial
from io import BytesIO

import httpx
from telegram import Update
from telegram.constants import ParseMode
from telegram.error import InvalidToken, TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .service import MAX_FILE_BYTES
from .telegram_report import prepare_reply

DEFAULT_API_URL = "http://127.0.0.1:8000"
REPORTS_PATH = "/api/v1/reports"
UPLOAD_HINT = f"Отправьте один файл .py как документ. Максимальный размер — {MAX_FILE_BYTES // 1024} КиБ."
TOO_LARGE = f"Файл превышает лимит {MAX_FILE_BYTES // 1024} КиБ. Отправьте файл меньшего размера."
API_UNAVAILABLE = (
    "Сервис анализа временно недоступен. Попробуйте отправить файл ещё раз."
)
ANALYSIS_TIMEOUT = (
    "Анализ занял слишком много времени. Попробуйте отправить файл ещё раз."
)
LOGGER = logging.getLogger(__name__)
BOT_DESCRIPTION = (
    "Помощник преподавателя для предварительной проверки лабораторных по Python. "
    "Проверяет синтаксис и оформление, показывает метрики функций и замечания по строкам. "
    + UPLOAD_HINT
)
INTRO = (
    "<b>Code Review Assistant</b> помогает с предварительной проверкой лабораторных по Python. "
    "Я проверю синтаксис и оформление, покажу метрики функций и отмечу строки, "
    "которые стоит посмотреть вручную.\n\n"
    "Чтобы начать, отправьте один файл <code>.py</code> как документ. "
    f"Лимит — {MAX_FILE_BYTES // 1024} КиБ."
)


class ReportError(Exception):
    """An analysis request failed with a message suitable for chat."""


async def request_report(client, api_url, filename, content):
    try:
        response = await client.post(
            f"{api_url.rstrip('/')}{REPORTS_PATH}",
            files={"file": (filename, content, "text/x-python")},
        )
    except httpx.TimeoutException as error:
        raise ReportError(ANALYSIS_TIMEOUT) from error
    except (httpx.RequestError, httpx.InvalidURL) as error:
        raise ReportError(API_UNAVAILABLE) from error

    if response.status_code == 413:
        raise ReportError(TOO_LARGE)
    if response.status_code == 503:
        raise ReportError(ANALYSIS_TIMEOUT)
    if response.status_code not in (200, 400):
        raise ReportError(API_UNAVAILABLE)
    try:
        payload = response.json()
        if response.status_code == 400:
            message = payload["error"]["message"]
            raise ReportError(
                message
                if isinstance(message, str) and len(message) <= 1000
                else UPLOAD_HINT
            )
        return prepare_reply(payload)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        LOGGER.warning("Unexpected report response from API")
        raise ReportError(API_UNAVAILABLE) from error


async def configure_description(application: Application):
    try:
        await application.bot.set_my_description(description=BOT_DESCRIPTION)
    except TelegramError as error:
        LOGGER.warning(
            "Telegram bot description update failed (%s)", type(error).__name__
        )


async def show_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        INTRO, parse_mode=ParseMode.HTML, do_quote=True
    )


async def show_upload_hint(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(UPLOAD_HINT, do_quote=True)


async def analyze_document(
    update: Update, context: ContextTypes.DEFAULT_TYPE, *, api_url
):
    message = update.effective_message
    document = message.document
    filename = document.file_name or ""
    if not filename.lower().endswith(".py"):
        await message.reply_text(UPLOAD_HINT, do_quote=True)
        return
    if document.file_size is not None and document.file_size > MAX_FILE_BYTES:
        await message.reply_text(TOO_LARGE, do_quote=True)
        return

    try:
        file = await document.get_file()
        content = await file.download_as_bytearray()
    except TelegramError:
        LOGGER.warning("Telegram document download failed")
        await message.reply_text(
            "Не удалось скачать файл из Telegram. Отправьте его ещё раз.", do_quote=True
        )
        return
    if len(content) > MAX_FILE_BYTES:
        await message.reply_text(TOO_LARGE, do_quote=True)
        return

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=3.0), trust_env=False
        ) as client:
            text, markdown = await request_report(
                client, api_url, filename, bytes(content)
            )
    except ReportError as error:
        await message.reply_text(str(error), do_quote=True)
        return

    if markdown is None:
        await message.reply_text(text, parse_mode=ParseMode.HTML, do_quote=True)
    else:
        await message.reply_document(
            document=BytesIO(markdown.encode("utf-8")),
            filename="report.md",
            caption=text,
            parse_mode=ParseMode.HTML,
            do_quote=True,
        )


async def log_bot_error(update, context: ContextTypes.DEFAULT_TYPE):
    LOGGER.error("Telegram handler failed (%s)", type(context.error).__name__)


def create_application(token, api_url=DEFAULT_API_URL):
    application = (
        Application.builder().token(token).post_init(configure_description).build()
    )
    private_chat = filters.ChatType.PRIVATE
    application.add_handler(
        CommandHandler(["start", "help"], show_help, filters=private_chat)
    )
    application.add_handler(
        MessageHandler(
            private_chat & filters.Document.ALL,
            partial(analyze_document, api_url=api_url),
        )
    )
    application.add_handler(
        MessageHandler(private_chat & ~filters.COMMAND, show_upload_hint)
    )
    application.add_error_handler(log_bot_error)
    return application


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN перед запуском бота.")
    api_url = (
        os.environ.get("CODE_REVIEW_API_URL", DEFAULT_API_URL).strip()
        or DEFAULT_API_URL
    )
    logging.basicConfig(level=logging.WARNING)
    try:
        create_application(token, api_url).run_polling(allowed_updates=["message"])
    except InvalidToken:
        raise SystemExit(
            "Telegram не принял токен. Проверьте TELEGRAM_BOT_TOKEN."
        ) from None
    except TelegramError:
        raise SystemExit(
            "Не удалось запустить Telegram-бота. Проверьте подключение к Telegram."
        ) from None


if __name__ == "__main__":
    main()

import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from telegram.constants import ParseMode
from telegram.error import NetworkError

from code_review_assistant.service import MAX_FILE_BYTES
from code_review_assistant.telegram_bot import (
    ANALYSIS_TIMEOUT,
    API_UNAVAILABLE,
    BOT_DESCRIPTION,
    DEFAULT_API_URL,
    INTRO,
    TOO_LARGE,
    UPLOAD_HINT,
    ReportError,
    analyze_document,
    configure_description,
    create_application,
    request_report,
    show_help,
)
from code_review_assistant.telegram_report import prepare_reply


def make_report(*, syntax_valid=True, style_issues=0):
    finding = {
        "code": "N802",
        "description": "Имя функции содержит прописные буквы",
        "line": 2,
        "column": 1,
        "detail": None,
        "recommendation": "Используйте строчные буквы.",
    }
    findings = [{**finding, "line": index + 2} for index in range(style_issues)]
    reasons = ["style_violations"] if findings else []
    if not syntax_valid:
        reasons = ["syntax_error"]
        findings = [
            {
                **finding,
                "code": "SYNTAX",
                "description": "Синтаксическая ошибка",
                "line": 1,
                "detail": "invalid syntax",
                "recommendation": None,
            }
        ]
    functions = [
        {"name": "compute", "line": 1, "complexity": 2, "length": 6, "nesting": 1}
    ]
    return {
        "filename": "lab.py",
        "syntax": {"valid": syntax_valid},
        "metrics": {
            "functions": functions if syntax_valid else None,
            "maintainability_index": 78.9 if syntax_valid else None,
        },
        "findings": findings,
        "manual_review": {"required": bool(reasons), "reasons": reasons},
    }


class TelegramReportTests(unittest.TestCase):
    def test_short_report_with_metrics_and_style_advice(self):
        text, attachment = prepare_reply(make_report(style_issues=1))
        self.assertIsNone(attachment)
        for expected in (
            "78.9 из 100",
            "<b>Функции</b>",
            "<code>compute</code> · строка 1",
            "• Цикломатическая сложность — 2",
            "• Длина — 6 стр.",
            "• Вложенность — 1",
            "Строка 2, столбец 1 · <code>N802</code>",
            "Рекомендация:",
            "замечаний по оформлению: 1",
        ):
            self.assertIn(expected, text)

    def test_function_cards_are_separated(self):
        report = make_report()
        report["metrics"]["functions"].append(
            {"name": "normalize", "line": 9, "complexity": 1, "length": 3, "nesting": 0}
        )
        text, attachment = prepare_reply(report)
        self.assertIsNone(attachment)
        self.assertLess(
            text.index("Индекс поддерживаемости"), text.index("<b>Функции</b>")
        )
        self.assertIn(
            "<b>Функции</b>\n"
            "<code>compute</code> · строка 1\n"
            "• Цикломатическая сложность — 2\n"
            "• Длина — 6 стр.\n"
            "• Вложенность — 1\n\n"
            "<code>normalize</code> · строка 9\n"
            "• Цикломатическая сложность — 1\n"
            "• Длина — 3 стр.\n"
            "• Вложенность — 0",
            text,
        )

    def test_syntax_error_report(self):
        text, attachment = prepare_reply(make_report(syntax_valid=False))
        self.assertIsNone(attachment)
        self.assertIn("Обнаружена синтаксическая ошибка", text)
        self.assertIn("недоступен", text)
        self.assertIn("invalid syntax", text)
        self.assertIn("Ручная проверка · синтаксическая ошибка", text)

    def test_long_report_keeps_all_findings_in_markdown(self):
        report = make_report(style_issues=70)
        report["filename"] = "[lab]<tag>.py"
        summary, attachment = prepare_reply(report)
        self.assertIn("замечаний по оформлению: 70", summary)
        self.assertIn("report.md", summary)
        self.assertTrue(attachment.startswith("# Отчёт статического анализа"))
        self.assertIn(r"\[lab\]&lt;tag&gt;.py", attachment)
        self.assertIn(
            "| Функция | Строка | Сложность | Длина, стр. | Вложенность |", attachment
        )
        self.assertIn("## Функции", attachment)
        self.assertIn("| compute | 1 | 2 | 6 | 1 |", attachment)
        self.assertEqual(summary.count("Индекс поддерживаемости"), 1)
        self.assertIn("Строка 71", attachment)
        self.assertEqual(attachment.count("**Рекомендация:**"), 70)

    def test_clean_report(self):
        text, attachment = prepare_reply(make_report())
        self.assertIsNone(attachment)
        self.assertIn("<b>Замечания</b>\nЗамечаний нет.", text)
        self.assertIn("Ручная проверка · отметок нет", text)

    def test_short_html_report_orders_findings_and_escapes_input(self):
        report = make_report(style_issues=2)
        report["filename"] = "<lab>&.py"
        report["findings"][1]["line"] = 1
        report["findings"][1]["detail"] = "x < y & z"
        text, attachment = prepare_reply(report)
        self.assertIsNone(attachment)
        self.assertLess(text.index("Строка 1"), text.index("Строка 2"))
        self.assertIn("<code>&lt;lab&gt;&amp;.py</code>", text)
        self.assertIn("x &lt; y &amp; z", text)

    def test_message_limit_is_based_on_visible_text(self):
        report = make_report(style_issues=1)
        report["findings"][0]["detail"] = "<" * 3000
        text, attachment = prepare_reply(report)
        self.assertGreater(len(text), 4096)
        self.assertIsNone(attachment)
        report["findings"][0]["detail"] = "🙂" * 2100
        summary, attachment = prepare_reply(report)
        self.assertIn("<code>report.md</code>", summary)
        self.assertIn("🙂" * 2100, attachment)


class TelegramClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_request_and_report(self):
        async def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), DEFAULT_API_URL + "/api/v1/reports")
            self.assertIn("multipart/form-data", request.headers["content-type"])
            body = await request.aread()
            self.assertIn(b'name="file"; filename="lab.py"', body)
            self.assertIn(b"print(1)", body)
            return httpx.Response(200, json=make_report())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            text, attachment = await request_report(
                client, DEFAULT_API_URL, "lab.py", b"print(1)\n"
            )
        self.assertIsNone(attachment)
        self.assertIn("Синтаксис корректен", text)

    async def test_http_errors(self):
        for status, payload, message in (
            (
                400,
                {"error": {"message": "Проверьте кодировку."}},
                "Проверьте кодировку.",
            ),
            (413, None, TOO_LARGE),
            (500, None, API_UNAVAILABLE),
            (503, None, ANALYSIS_TIMEOUT),
        ):
            with self.subTest(status=status):
                transport = httpx.MockTransport(
                    lambda request, status=status, payload=payload: httpx.Response(
                        status, json=payload
                    )
                )
                async with httpx.AsyncClient(transport=transport) as client:
                    with self.assertRaises(ReportError) as error:
                        await request_report(
                            client, DEFAULT_API_URL, "lab.py", b"pass\n"
                        )
                self.assertEqual(str(error.exception), message)

    async def test_http_transport_errors(self):
        for failure, message in (
            (httpx.ConnectError("unreachable"), API_UNAVAILABLE),
            (httpx.ReadTimeout("mock timeout"), ANALYSIS_TIMEOUT),
        ):
            with self.subTest(failure=type(failure).__name__):
                client = Mock(post=AsyncMock(side_effect=failure))
                with self.assertRaises(ReportError) as error:
                    await request_report(client, DEFAULT_API_URL, "lab.py", b"pass\n")
                self.assertEqual(str(error.exception), message)


class TelegramHandlerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.file = Mock(
            download_as_bytearray=AsyncMock(return_value=bytearray(b"pass\n"))
        )
        self.document = Mock(
            file_name="lab.py", file_size=5, get_file=AsyncMock(return_value=self.file)
        )
        self.message = Mock(
            document=self.document, reply_text=AsyncMock(), reply_document=AsyncMock()
        )
        self.update = Mock(effective_message=self.message)

    def test_application_registers_start_and_document_handlers(self):
        application = create_application("123:test-token")
        start_handler, document_handler, _ = application.handlers[0]
        self.assertIn("start", start_handler.commands)
        self.assertIs(application.post_init, configure_description)
        self.assertIs(document_handler.callback.func, analyze_document)

    async def test_start_instructions(self):
        await show_help(self.update, None)
        self.message.reply_text.assert_awaited_once_with(
            INTRO, parse_mode=ParseMode.HTML, do_quote=True
        )
        self.assertIn("<code>.py</code>", INTRO)
        self.assertIn("100 КиБ", INTRO)

    async def test_startup_configures_description(self):
        api = Mock(set_my_description=AsyncMock())
        await configure_description(Mock(bot=api))
        api.set_my_description.assert_awaited_once_with(description=BOT_DESCRIPTION)
        self.assertLessEqual(len(BOT_DESCRIPTION), 512)

    async def test_startup_description_failure_is_handled(self):
        api = Mock(set_my_description=AsyncMock(side_effect=NetworkError("test")))
        with self.assertLogs("code_review_assistant.telegram_bot", level="WARNING"):
            await configure_description(Mock(bot=api))

    async def test_rejects_invalid_filename_and_size_before_download(self):
        for name, size, expected in (
            ("README.md", 10, UPLOAD_HINT),
            ("large.py", MAX_FILE_BYTES + 1, TOO_LARGE),
        ):
            with self.subTest(name=name):
                self.document.file_name, self.document.file_size = name, size
                await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
                self.message.reply_text.assert_awaited_with(expected, do_quote=True)
        self.document.get_file.assert_not_awaited()

    async def test_rejects_oversized_content_when_metadata_missing(self):
        self.document.file_size = None
        self.file.download_as_bytearray.return_value = bytearray(MAX_FILE_BYTES + 1)
        await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
        self.message.reply_text.assert_awaited_once_with(TOO_LARGE, do_quote=True)

    async def test_telegram_download_error(self):
        self.document.get_file.side_effect = NetworkError("mock download failure")
        with self.assertLogs("code_review_assistant.telegram_bot", level="WARNING"):
            await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
        self.assertIn(
            "Не удалось скачать файл", self.message.reply_text.call_args.args[0]
        )

    async def test_reply_text_or_markdown_document(self):
        with patch(
            "code_review_assistant.telegram_bot.request_report", new_callable=AsyncMock
        ) as http:
            http.return_value = ("короткий отчёт", None)
            await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
            self.message.reply_text.assert_awaited_once_with(
                "короткий отчёт", parse_mode=ParseMode.HTML, do_quote=True
            )
            self.assertEqual(
                http.call_args.args[1:], (DEFAULT_API_URL, "lab.py", b"pass\n")
            )

            http.return_value = ("резюме", "# Полный отчёт")
            await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
            attachment = self.message.reply_document.call_args.kwargs
            self.assertEqual(attachment["filename"], "report.md")
            self.assertEqual(attachment["caption"], "резюме")
            self.assertTrue(attachment["do_quote"])
            self.assertEqual(attachment["parse_mode"], ParseMode.HTML)
            self.assertEqual(attachment["document"].read().decode(), "# Полный отчёт")

    async def test_error_from_api_is_replied_in_chat(self):
        with patch(
            "code_review_assistant.telegram_bot.request_report",
            side_effect=ReportError(API_UNAVAILABLE),
        ):
            await analyze_document(self.update, None, api_url=DEFAULT_API_URL)
        self.message.reply_text.assert_awaited_once_with(API_UNAVAILABLE, do_quote=True)

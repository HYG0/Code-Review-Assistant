import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from code_review_assistant.api import create_app
from code_review_assistant.service import MAX_FILE_BYTES

REPORTS = "/api/v1/reports"


class ReportApiTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def upload(self, source, filename="lab.py"):
        return self.client.post(REPORTS, data={"file": (io.BytesIO(source), filename)})

    def test_clean_file_and_metrics(self):
        response = self.upload(
            b"def check(value):\n    if value:\n        return 1\n    return 0\n"
        )
        self.assertEqual(response.status_code, 200)
        report = response.json
        self.assertTrue(report["syntax"]["valid"])
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["manual_review"], {"required": False, "reasons": []})
        self.assertEqual(
            report["metrics"]["functions"],
            [
                {
                    "name": "check",
                    "line": 1,
                    "complexity": 2,
                    "length": 4,
                    "nesting": 1,
                }
            ],
        )
        self.assertGreaterEqual(report["metrics"]["maintainability_index"], 0)
        self.assertLessEqual(report["metrics"]["maintainability_index"], 100)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_style_findings_with_locations_and_recommendations(self):
        report = self.upload(
            b"def CountPositive(values):  # noqa: N802\n    return values\n"
        ).json
        finding = report["findings"][0]
        self.assertEqual((finding["code"], finding["line"]), ("N802", 1))
        self.assertTrue(finding["description"])
        self.assertTrue(finding["recommendation"])
        self.assertEqual(
            report["manual_review"],
            {
                "required": True,
                "reasons": ["style_violations"],
            },
        )

    def test_syntax_errors_are_reports_with_unavailable_metrics(self):
        for source in (b"def broken(:\n", b"return 1\n"):
            with self.subTest(source=source):
                response = self.upload(source)
                self.assertEqual(response.status_code, 200)
                report = response.json
                self.assertFalse(report["syntax"]["valid"])
                self.assertEqual(report["findings"][0]["line"], 1)
                self.assertEqual(report["findings"][0]["code"], "SYNTAX")
                self.assertEqual(
                    report["metrics"],
                    {
                        "functions": None,
                        "maintainability_index": None,
                    },
                )
                self.assertEqual(
                    report["manual_review"],
                    {
                        "required": True,
                        "reasons": ["syntax_error"],
                    },
                )

    def test_invalid_uploads_have_json_errors(self):
        responses = (
            self.client.post(REPORTS, json={"file": "source"}),
            self.client.post(REPORTS, data={}, content_type="multipart/form-data"),
            self.client.post(
                REPORTS,
                data={
                    "file": [(io.BytesIO(b""), "one.py"), (io.BytesIO(b""), "two.py")],
                },
            ),
            self.upload(b"print(1)\n", "sample.txt"),
            self.upload(b"\xff\xff"),
        )
        self.assertEqual(
            [response.status_code for response in responses], [415, 400, 400, 400, 400]
        )
        self.assertTrue(
            all(response.json["error"]["message"] for response in responses)
        )

    def test_exact_file_limit_is_accepted(self):
        line = b"# sample\n"
        source = (line * (MAX_FILE_BYTES // len(line) + 1))[:MAX_FILE_BYTES]
        self.assertEqual(len(source), MAX_FILE_BYTES)
        self.assertEqual(self.upload(source).status_code, 200)
        self.assertEqual(self.upload(source + b"#").status_code, 413)
        self.assertEqual(self.upload(source * 2).status_code, 413)

    def test_source_is_never_executed(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "created-by-submission"
            source = (
                f"from pathlib import Path\nPath({str(marker)!r}).touch()\n".encode()
            )
            self.assertTrue(self.upload(source).json["syntax"]["valid"])
            self.assertFalse(marker.exists())

    def test_retry_after_analysis_timeout(self):
        with patch(
            "code_review_assistant.api.analyze_submission",
            side_effect=subprocess.TimeoutExpired("worker", timeout=4),
        ):
            response = self.upload(b"pass\n")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error"]["code"], "analysis_timeout")
        self.assertEqual(self.upload(b"pass\n").status_code, 200)

    def test_retry_after_internal_failure(self):
        with patch(
            "code_review_assistant.api.analyze_submission",
            side_effect=RuntimeError("simulated"),
        ):
            response = self.upload(b"pass\n")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json["error"]["code"], "analysis_failed")
        self.assertEqual(self.upload(b"pass\n").status_code, 200)

    def test_python_source_encoding_and_flat_elif(self):
        source = (
            "# coding: cp1251\n"
            "def check(value):\n"
            "    if value > 0:\n"
            "        return 'да'\n"
            "    elif value < 0:\n"
            "        return 'нет'\n"
        )
        response = self.upload(source.encode("cp1251"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["metrics"]["functions"][0]["nesting"], 1)

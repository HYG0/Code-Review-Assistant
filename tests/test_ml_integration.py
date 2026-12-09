"""Integration tests for the ML layer: worker -> service -> API -> Telegram.

Covers the production integration:

* worker payload: report + ML features + feature schema version/hash +
  significant lines; extractor failure degrades to ``features: null`` with the
  static report preserved and exit code 0; no sklearn import in the worker;
* ``service.analyze_submission``: passes report/features/significant_lines
  through and tolerates an old worker payload;
* API ``ai_analysis``: ``available`` / ``syntax_error`` / ``insufficient_code``
  / ``model_unavailable``; numbers are null (never 0) outside ``available``;
  existing response fields/error codes are unchanged;
* Telegram HTML/Markdown ML section, including old reports without
  ``ai_analysis``;
* OpenAPI documents the new block.

Run: ``python -m unittest discover -s tests -v`` from the project root.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from html import unescape
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import BaseEstimator

from code_review_assistant import worker as worker_module
from code_review_assistant.analyzer import decode_source
from code_review_assistant.api import (
    STATUS_AVAILABLE,
    STATUS_INSUFFICIENT_CODE,
    STATUS_MODEL_UNAVAILABLE,
    STATUS_SYNTAX_ERROR,
    clear_predictor_cache,
    create_app,
)
from code_review_assistant.ml import schema
from code_review_assistant.ml.features import count_significant_lines
from code_review_assistant.ml.schema import MIN_SIGNIFICANT_LINES
from code_review_assistant.service import InputError, analyze_submission
from code_review_assistant.telegram_report import (
    AI_DISCLAIMER,
    TELEGRAM_TEXT_LIMIT,
    prepare_reply,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = "/api/v1/reports"
LAB_SOURCE = (PROJECT_ROOT / "examples" / "lab.py").read_bytes()

#: Valid Python with >= MIN_SIGNIFICANT_LINES code lines (for "available").
MULTILINE_SOURCE = (
    b"def compute(values):\n"
    b"    total = 0\n"
    b"    for value in values:\n"
    b"        if value > 0:\n"
    b"            total += value\n"
    b"        else:\n"
    b"            total -= value\n"
    b"    return total\n"
    b"\n"
    b"\n"
    b"def normalize(value):\n"
    b"    return str(value).strip()\n"
)

SYNTAX_ERROR_SOURCE = b"def broken(:\n"
INVALID_UTF8_SOURCE = b"\xff\xfe\x00bad"


def all_features(value: float = 0.5) -> dict[str, float]:
    """A schema-complete feature mapping (order irrelevant for the predictor)."""
    return {name: value for name in schema.FEATURE_NAMES}


def static_report(
    *,
    syntax_ok: bool = True,
    findings: list | None = None,
    functions: list | None = None,
    maintainability: float | None = 80.0,
) -> dict:
    return {
        "syntax_ok": syntax_ok,
        "findings": [] if findings is None else findings,
        "functions": [] if functions is None else functions,
        "maintainability": maintainability if syntax_ok else None,
    }


def python_executable() -> str:
    """Interpreter running this test (the project ``.venv`` in normal runs)."""
    return sys.executable


def run_worker(content: bytes, *, timeout: float = 30.0):
    return subprocess.run(
        [python_executable(), "-m", "code_review_assistant.worker"],
        input=content,
        capture_output=True,
        cwd=PROJECT_ROOT,
        timeout=timeout,
    )


class WorkerPayloadTests(unittest.TestCase):
    def test_payload_has_report_features_schema_and_significant_lines(self):
        proc = run_worker(MULTILINE_SOURCE)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode()[-2000:])
        payload = json.loads(proc.stdout)
        self.assertEqual(
            set(payload),
            {
                "report",
                "features",
                "feature_schema_version",
                "feature_schema_hash",
                "significant_lines",
            },
        )
        report = payload["report"]
        self.assertTrue(report["syntax_ok"])
        self.assertIsInstance(report["functions"], list)
        features = payload["features"]
        self.assertIsInstance(features, dict)
        self.assertEqual(tuple(features), schema.FEATURE_NAMES)
        for name, value in features.items():
            self.assertTrue(
                value is None
                or (isinstance(value, float) and math.isfinite(value)),
                f"non-JSON value for {name}: {value!r}",
            )
        self.assertEqual(payload["feature_schema_version"], schema.FEATURE_SCHEMA_VERSION)
        self.assertEqual(payload["feature_schema_hash"], schema.schema_hash())
        expected_lines = count_significant_lines(decode_source(MULTILINE_SOURCE))
        self.assertEqual(payload["significant_lines"], expected_lines)
        self.assertGreaterEqual(expected_lines, MIN_SIGNIFICANT_LINES)

    def test_worker_output_is_strict_json_without_nan_tokens(self):
        for source in (MULTILINE_SOURCE, SYNTAX_ERROR_SOURCE, b""):
            with self.subTest(source=source[:20]):
                proc = run_worker(source)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode()[-2000:])
                text = proc.stdout.decode("utf-8")
                self.assertNotIn("NaN", text)
                self.assertNotIn("Infinity", text)
                payload = json.loads(text)
                self.assertIn("report", payload)
                self.assertIn("features", payload)

    def test_syntax_error_keeps_report_and_schema_metadata(self):
        proc = run_worker(SYNTAX_ERROR_SOURCE)
        self.assertEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["report"]["syntax_ok"])
        self.assertIsNone(payload["report"]["functions"])
        self.assertIsNone(payload["report"]["maintainability"])
        self.assertEqual(payload["feature_schema_version"], schema.FEATURE_SCHEMA_VERSION)
        self.assertEqual(payload["feature_schema_hash"], schema.schema_hash())

    def test_input_error_payload_shape_unchanged(self):
        proc = run_worker(INVALID_UTF8_SOURCE)
        self.assertEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout)
        self.assertEqual(set(payload), {"input_error"})
        self.assertTrue(payload["input_error"])

    def test_extractor_failure_degrades_to_null_without_failing_worker(self):
        class _FakeStdin:
            def __init__(self, data: bytes):
                self.buffer = io.BytesIO(data)

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(worker_module.sys, "stdin", _FakeStdin(MULTILINE_SOURCE)), patch(
            "code_review_assistant.worker.extract_features",
            side_effect=RuntimeError("simulated extractor failure"),
        ), redirect_stdout(stdout), redirect_stderr(stderr):
            worker_module.main()

        payload = json.loads(stdout.getvalue())
        self.assertIsNone(payload["features"])
        self.assertTrue(payload["report"]["syntax_ok"])
        self.assertIsInstance(payload["significant_lines"], int)
        self.assertEqual(payload["feature_schema_version"], schema.FEATURE_SCHEMA_VERSION)
        self.assertTrue(payload["report"]["findings"] is not None)
        self.assertIn("ML feature extraction failed", stderr.getvalue())

    def test_worker_does_not_import_sklearn(self):
        probe = (
            "import sys\n"
            "import code_review_assistant.worker as worker\n"
            "worker.main()\n"
            "print('SKLEARN' if 'sklearn' in sys.modules else 'CLEAN', file=sys.stderr)\n"
            "print('NUMPY' if 'numpy' in sys.modules else 'NONUMPY', file=sys.stderr)\n"
        )
        proc = subprocess.run(
            [python_executable(), "-c", probe],
            input=LAB_SOURCE,
            capture_output=True,
            cwd=PROJECT_ROOT,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode()[-2000:])
        markers = proc.stderr.decode().strip().splitlines()[-2:]
        self.assertIn("CLEAN", markers)
        self.assertIn("NONUMPY", markers)
        payload = json.loads(proc.stdout)
        self.assertIn("report", payload)


class _FakeWorker:
    def __init__(self, payload: dict, returncode: int = 0):
        self.payload = payload
        self.returncode = returncode
        self.pid = 123456

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def communicate(self, input=None, timeout=None):
        return json.dumps(self.payload).encode("utf-8"), b""


class ServicePassthroughTests(unittest.TestCase):
    def _run_service(self, payload: dict) -> dict:
        with patch(
            "code_review_assistant.service.subprocess.Popen",
            return_value=_FakeWorker(payload),
        ):
            return analyze_submission("lab.py", b"pass\n")

    def test_returns_report_features_and_significant_lines(self):
        report = static_report()
        features = all_features()
        result = self._run_service(
            {
                "report": report,
                "features": features,
                "significant_lines": 12,
                "feature_schema_version": schema.FEATURE_SCHEMA_VERSION,
                "feature_schema_hash": schema.schema_hash(),
            }
        )
        self.assertEqual(result["report"], report)
        self.assertEqual(result["features"], features)
        self.assertEqual(result["significant_lines"], 12)
        self.assertEqual(
            result["feature_schema_version"], schema.FEATURE_SCHEMA_VERSION
        )
        self.assertEqual(result["feature_schema_hash"], schema.schema_hash())

    def test_tolerates_old_worker_payload_without_ml_keys(self):
        report = static_report()
        result = self._run_service({"report": report})
        self.assertEqual(result["report"], report)
        self.assertIsNone(result["features"])
        self.assertIsNone(result["significant_lines"])
        self.assertNotIn("feature_schema_version", result)
        self.assertNotIn("feature_schema_hash", result)

    def test_tolerates_non_mapping_features(self):
        result = self._run_service(
            {"report": static_report(), "features": ["not", "a", "mapping"]}
        )
        self.assertIsNone(result["features"])

    def test_input_error_is_still_raised(self):
        with self.assertRaises(InputError):
            self._run_service({"input_error": "Не удалось прочитать файл."})

    def test_invalid_report_payload_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            self._run_service({"features": all_features()})

    def test_timeout_and_killpg_behaviour_is_untouched(self):
        class _SlowWorker(_FakeWorker):
            def __init__(self):
                super().__init__({})
                self.calls = 0

            def communicate(self, input=None, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise subprocess.TimeoutExpired("worker", timeout=4)
                return b"", b""

        with patch(
            "code_review_assistant.service.subprocess.Popen",
            return_value=_SlowWorker(),
        ), patch("code_review_assistant.service.os.killpg") as killpg:
            with self.assertRaises(subprocess.TimeoutExpired):
                analyze_submission("lab.py", b"pass\n")
        killpg.assert_called_once()


class _FakeAnalysis:
    def __init__(
        self,
        *,
        status: str,
        ai_probability=None,
        conditional_ai_ratio=None,
        estimated_ai_ratio=None,
        model_version=None,
    ):
        self._payload = {
            "status": status,
            "ai_probability": ai_probability,
            "conditional_ai_ratio": conditional_ai_ratio,
            "estimated_ai_ratio": estimated_ai_ratio,
            "model_version": model_version,
        }

    def as_dict(self):
        return dict(self._payload)


class _FakePredictor:
    def __init__(self, result):
        self.result = result
        self.calls: list[tuple[dict, int | None]] = []

    def predict(self, features, significant_lines=None):
        self.calls.append((features, significant_lines))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def available_analysis() -> _FakeAnalysis:
    return _FakeAnalysis(
        status=STATUS_AVAILABLE,
        ai_probability=0.94,
        conditional_ai_ratio=0.34,
        estimated_ai_ratio=0.3196,
        model_version="1.0.0",
    )


def service_result(
    *,
    report: dict | None = None,
    features=all_features(),
    significant_lines=12,
    schema_version=schema.FEATURE_SCHEMA_VERSION,
    schema_hash=schema.schema_hash(),
    include_schema: bool = True,
) -> dict:
    result = {
        "report": static_report() if report is None else report,
        "features": features,
        "significant_lines": significant_lines,
    }
    if include_schema:
        result["feature_schema_version"] = schema_version
        result["feature_schema_hash"] = schema_hash
    return result


def api_module_statuses():
    from code_review_assistant import api

    return api.AI_ANALYSIS_STATUSES


class ApiAiAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()

    def tearDown(self):
        clear_predictor_cache()

    def _post(self, source: bytes = MULTILINE_SOURCE, filename: str = "lab.py"):
        return self.client.post(
            REPORTS, data={"file": (io.BytesIO(source), filename)}
        )

    def _post_with_analysis(self, result: dict):
        with patch(
            "code_review_assistant.api.analyze_submission", return_value=result
        ):
            return self._post()

    def test_available_analysis_from_override_predictor(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        response = self._post_with_analysis(service_result())
        self.assertEqual(response.status_code, 200)
        report = response.json
        ai = report["ai_analysis"]
        self.assertEqual(ai["status"], STATUS_AVAILABLE)
        self.assertAlmostEqual(ai["ai_probability"], 0.94)
        self.assertAlmostEqual(ai["conditional_ai_ratio"], 0.34)
        self.assertAlmostEqual(
            ai["estimated_ai_ratio"],
            ai["ai_probability"] * ai["conditional_ai_ratio"],
        )
        self.assertEqual(ai["model_version"], "1.0.0")
        # Static contract unchanged.
        self.assertEqual(report["filename"], "lab.py")
        self.assertTrue(report["syntax"]["valid"])
        self.assertEqual(report["findings"], [])
        self.assertEqual(
            report["manual_review"], {"required": False, "reasons": []}
        )
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(len(predictor.calls), 1)
        self.assertEqual(predictor.calls[0][1], 12)

    def test_numbers_are_fractions(self):
        self.app.config["AI_PREDICTOR"] = _FakePredictor(available_analysis())
        ai = self._post_with_analysis(service_result()).json["ai_analysis"]
        for key in ("ai_probability", "conditional_ai_ratio", "estimated_ai_ratio"):
            self.assertGreaterEqual(ai[key], 0.0)
            self.assertLessEqual(ai[key], 1.0)

    def test_syntax_error_status_skips_model(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        result = service_result(
            report=static_report(syntax_ok=False, maintainability=None),
            features=None,
            significant_lines=None,
        )
        report = self._post_with_analysis(result).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_SYNTAX_ERROR)
        self._assert_null_numbers(report["ai_analysis"])
        self.assertEqual(predictor.calls, [])

    def test_insufficient_code_skips_model(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        result = service_result(significant_lines=MIN_SIGNIFICANT_LINES - 1)
        report = self._post_with_analysis(result).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_INSUFFICIENT_CODE)
        self._assert_null_numbers(report["ai_analysis"])
        self.assertEqual(predictor.calls, [])

    def test_missing_features_is_model_unavailable(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        report = self._post_with_analysis(
            service_result(features=None, significant_lines=12)
        ).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)
        self._assert_null_numbers(report["ai_analysis"])
        self.assertEqual(predictor.calls, [])
        # Static report is preserved.
        self.assertTrue(report["syntax"]["valid"])
        self.assertEqual(report["metrics"]["functions"], [])
        self.assertIn("findings", report)

    def test_feature_schema_version_mismatch_is_model_unavailable(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        result = service_result(schema_version="hca-file-features-v1")
        report = self._post_with_analysis(result).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)
        self.assertEqual(predictor.calls, [])

    def test_feature_schema_hash_mismatch_is_model_unavailable(self):
        self.app.config["AI_PREDICTOR"] = _FakePredictor(available_analysis())
        result = service_result(schema_hash="0" * 64)
        report = self._post_with_analysis(result).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)

    def test_old_payload_without_schema_metadata_still_predicts(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        result = service_result(include_schema=False)
        report = self._post_with_analysis(result).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_AVAILABLE)
        self.assertEqual(len(predictor.calls), 1)

    def test_predictor_failure_is_model_unavailable(self):
        self.app.config["AI_PREDICTOR"] = _FakePredictor(
            RuntimeError("simulated inference failure")
        )
        report = self._post_with_analysis(service_result()).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)
        self._assert_null_numbers(report["ai_analysis"])
        self.assertTrue(report["syntax"]["valid"])

    def test_invalid_predictor_output_is_model_unavailable(self):
        self.app.config["AI_PREDICTOR"] = _FakePredictor(
            _FakeAnalysis(
                status=STATUS_AVAILABLE,
                ai_probability=1.5,
                conditional_ai_ratio=0.5,
                estimated_ai_ratio=0.75,
                model_version="1.0.0",
            )
        )
        report = self._post_with_analysis(service_result()).json
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)
        self._assert_null_numbers(report["ai_analysis"])

    def test_unsupported_language_status_is_passed_through(self):
        self.app.config["AI_PREDICTOR"] = _FakePredictor(
            _FakeAnalysis(status="unsupported_language")
        )
        report = self._post_with_analysis(service_result()).json
        self.assertEqual(
            report["ai_analysis"]["status"], "unsupported_language"
        )
        self._assert_null_numbers(report["ai_analysis"])

    def test_api_status_constants_match_predictor(self):
        from code_review_assistant.ml import predictor

        self.assertEqual(
            api_module_statuses(),
            predictor.ANALYSIS_STATUSES,
        )

    def test_missing_model_artifacts_is_model_unavailable(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            with patch.dict(
                os.environ, {"CODE_REVIEW_ML_MODEL_DIR": empty_dir}, clear=False
            ):
                clear_predictor_cache()
                app = create_app()
                client = app.test_client()
                response = client.post(
                    REPORTS,
                    data={"file": (io.BytesIO(MULTILINE_SOURCE), "lab.py")},
                )
                report = response.json
        self.assertEqual(response.status_code, 200)
        self.assertEqual(report["ai_analysis"]["status"], STATUS_MODEL_UNAVAILABLE)
        self._assert_null_numbers(report["ai_analysis"])
        self.assertTrue(report["syntax"]["valid"])
        clear_predictor_cache()

    def test_error_responses_do_not_add_ai_analysis(self):
        response = self.client.post(REPORTS, json={"file": "source"})
        self.assertEqual(response.status_code, 415)
        self.assertNotIn("ai_analysis", response.json)
        self.assertEqual(response.json["error"]["code"], "unsupported_media_type")

    def test_timeout_response_is_unchanged(self):
        with patch(
            "code_review_assistant.api.analyze_submission",
            side_effect=subprocess.TimeoutExpired("worker", timeout=4),
        ):
            response = self._post(LAB_SOURCE)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error"]["code"], "analysis_timeout")
        self.assertNotIn("ai_analysis", response.json)

    def _assert_null_numbers(self, ai: dict) -> None:
        for key in (
            "ai_probability",
            "conditional_ai_ratio",
            "estimated_ai_ratio",
        ):
            self.assertIsNone(ai[key], f"{key} must be null, not 0")


class _FakeArtifactClassifier(BaseEstimator):
    """Picklable classifier-like artefact for the real predictor test."""

    def __init__(self):
        self.classes_ = np.array([0, 1])
        self.fitted_ = True

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        return np.tile(np.array([0.06, 0.94]), (np.asarray(X).shape[0], 1))


class _FakeArtifactRegressor(BaseEstimator):
    """Picklable regressor-like artefact for the real predictor test."""

    def __init__(self):
        self.fitted_ = True

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.full(np.asarray(X).shape[0], 0.34, dtype=float)


class RealArtifactsApiTests(unittest.TestCase):
    """End-to-end: real worker + real ``ml.predictor`` with fake estimators."""

    def setUp(self):
        clear_predictor_cache()
        self._tmp = tempfile.TemporaryDirectory()
        self.model_dir = Path(self._tmp.name)

    def tearDown(self):
        from code_review_assistant.ml.predictor import clear_artifact_cache

        clear_artifact_cache()
        clear_predictor_cache()
        self._tmp.cleanup()

    def _write_artifacts(self):
        import importlib.metadata

        import joblib

        from code_review_assistant.ml.classifier import CLASSIFIER_MODEL_VERSION
        from code_review_assistant.ml.hurdle import HURDLE_MODEL_VERSION
        from code_review_assistant.ml.predictor import ARTIFACT_SCHEMA_VERSION

        joblib.dump(_FakeArtifactClassifier(), self.model_dir / "classifier.joblib")
        joblib.dump(_FakeArtifactRegressor(), self.model_dir / "regressor.joblib")
        metadata = {
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "model_version": "1.0.0-test",
            "feature_schema_version": schema.FEATURE_SCHEMA_VERSION,
            "feature_schema_hash": schema.schema_hash(),
            "feature_names": list(schema.FEATURE_NAMES),
            "hurdle_model_version": HURDLE_MODEL_VERSION,
            "classifier": {
                "artifact": "classifier.joblib",
                "model_version": CLASSIFIER_MODEL_VERSION,
                "calibration": "none",
            },
            "regressor": {
                "artifact": "regressor.joblib",
                "model_version": "regressor-1.0.0-test",
            },
            "dependencies": {
                "scikit_learn": importlib.metadata.version("scikit-learn"),
                "numpy": np.__version__,
                "joblib": importlib.metadata.version("joblib"),
            },
        }
        (self.model_dir / "metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    def test_available_status_through_real_predictor(self):
        self._write_artifacts()
        with patch.dict(
            os.environ, {"CODE_REVIEW_ML_MODEL_DIR": str(self.model_dir)}, clear=False
        ):
            clear_predictor_cache()
            app = create_app()
            client = app.test_client()
            response = client.post(
                REPORTS, data={"file": (io.BytesIO(MULTILINE_SOURCE), "lab.py")}
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:2000])
        report = response.json
        ai = report["ai_analysis"]
        self.assertEqual(ai["status"], STATUS_AVAILABLE)
        self.assertAlmostEqual(ai["ai_probability"], 0.94, places=5)
        self.assertAlmostEqual(ai["conditional_ai_ratio"], 0.34, places=5)
        self.assertAlmostEqual(ai["estimated_ai_ratio"], 0.94 * 0.34, places=5)
        self.assertEqual(ai["model_version"], "1.0.0-test")
        self.assertTrue(report["syntax"]["valid"])
        self.assertGreaterEqual(
            report["metrics"]["maintainability_index"], 0.0
        )
        self.assertLessEqual(
            report["metrics"]["maintainability_index"], 100.0
        )


def telegram_report_fixture(*, ai_analysis: dict | None = None) -> dict:
    """Minimal API-shaped report for telegram report tests (no ML by default)."""
    report = {
        "filename": "lab.py",
        "syntax": {"valid": True},
        "metrics": {
            "functions": [
                {
                    "name": "compute",
                    "line": 1,
                    "complexity": 2,
                    "length": 6,
                    "nesting": 1,
                }
            ],
            "maintainability_index": 78.9,
        },
        "findings": [],
        "manual_review": {"required": False, "reasons": []},
    }
    if ai_analysis is not None:
        report["ai_analysis"] = ai_analysis
    return report


def available_ai_block() -> dict:
    return {
        "status": STATUS_AVAILABLE,
        "ai_probability": 0.94,
        "conditional_ai_ratio": 0.34,
        "estimated_ai_ratio": 0.3196,
        "model_version": "1.0.0",
    }


HTML_TAGS = re.compile(r"</?(?:b|code|i)>")


def visible_length(text: str) -> int:
    return len(unescape(HTML_TAGS.sub("", text)).encode("utf-16-le")) // 2


class TelegramAiSectionTests(unittest.TestCase):
    def test_html_section_for_available_analysis(self):
        text, attachment = prepare_reply(
            telegram_report_fixture(ai_analysis=available_ai_block())
        )
        self.assertIsNone(attachment)
        self.assertIn("ML-анализ авторства", text)
        self.assertIn("Вероятность присутствия AI-кода: 94%", text)
        self.assertIn("Предполагаемая доля AI-кода: 32%", text)
        self.assertIn("Версия модели: 1.0.0", text)
        self.assertIn("не доказывают использование ИИ", text)
        self.assertNotIn("conditional", text)
        self.assertNotIn("0.94", text)
        self.assertLessEqual(visible_length(text), TELEGRAM_TEXT_LIMIT)

    def test_html_section_after_overview(self):
        text, _ = prepare_reply(
            telegram_report_fixture(ai_analysis=available_ai_block())
        )
        self.assertLess(
            text.index("Индекс поддерживаемости"), text.index("ML-анализ авторства")
        )
        self.assertLess(
            text.index("ML-анализ авторства"), text.index("<b>Замечания</b>")
        )

    def test_html_section_for_unavailable_model(self):
        text, _ = prepare_reply(
            telegram_report_fixture(
                ai_analysis={
                    "status": STATUS_MODEL_UNAVAILABLE,
                    "ai_probability": None,
                    "conditional_ai_ratio": None,
                    "estimated_ai_ratio": None,
                    "model_version": None,
                }
            )
        )
        self.assertIn("ML-анализ авторства", text)
        self.assertIn("ML-оценка недоступна (модель недоступна)", text)
        self.assertNotIn("%", text)
        self.assertIn("Синтаксис корректен", text)

    def test_html_section_for_insufficient_code(self):
        text, _ = prepare_reply(
            telegram_report_fixture(
                ai_analysis={
                    "status": STATUS_INSUFFICIENT_CODE,
                    "ai_probability": None,
                    "conditional_ai_ratio": None,
                    "estimated_ai_ratio": None,
                    "model_version": None,
                }
            )
        )
        self.assertIn("ML-оценка недоступна (слишком мало кода)", text)

    def test_old_reports_without_ai_analysis_keep_previous_output(self):
        with_ai, _ = prepare_reply(
            telegram_report_fixture(ai_analysis=available_ai_block())
        )
        without_ai, attachment = prepare_reply(telegram_report_fixture())
        self.assertIsNone(attachment)
        self.assertNotIn("ML-анализ авторства", without_ai)
        self.assertNotIn("ML-оценка", without_ai)
        self.assertIn("<b>Замечания</b>", without_ai)
        self.assertLess(len(without_ai), len(with_ai))

    def test_markdown_section_for_long_report(self):
        report = telegram_report_fixture(ai_analysis=available_ai_block())
        finding = {
            "code": "N802",
            "description": "Имя функции содержит прописные буквы",
            "line": 2,
            "column": 1,
            "detail": None,
            "recommendation": "Используйте строчные буквы.",
        }
        report["findings"] = [{**finding, "line": index + 2} for index in range(70)]
        report["manual_review"] = {"required": True, "reasons": ["style_violations"]}
        summary, attachment = prepare_reply(report)
        self.assertIsNotNone(attachment)
        self.assertIn("ML-анализ авторства", summary)
        self.assertIn("Вероятность присутствия AI-кода: 94%", summary)
        self.assertIn("## ML-анализ авторства", attachment)
        self.assertIn("**Вероятность присутствия AI-кода:** 94%", attachment)
        self.assertIn("**Предполагаемая доля AI-кода:** 32%", attachment)
        self.assertIn("**Версия модели:** 1.0.0", attachment)
        self.assertIn(AI_DISCLAIMER, attachment)
        self.assertLessEqual(visible_length(summary), TELEGRAM_TEXT_LIMIT)
        self.assertIn("## Замечания", attachment)
        self.assertIn("| compute | 1 | 2 | 6 | 1 |", attachment)

    def test_short_report_with_ai_stays_in_message(self):
        report = telegram_report_fixture(ai_analysis=available_ai_block())
        text, attachment = prepare_reply(report)
        self.assertIsNone(attachment)
        self.assertLessEqual(visible_length(text), TELEGRAM_TEXT_LIMIT)
        self.assertIn("<b>Отчёт по</b>", text)

    def test_ai_section_escapes_model_version(self):
        block = available_ai_block()
        block["model_version"] = "<1.0&x>"
        report = telegram_report_fixture(ai_analysis=block)
        html, attachment = prepare_reply(report)
        self.assertIsNone(attachment)
        self.assertIn("&lt;1.0&amp;x&gt;", html)
        self.assertNotIn("<1.0&x>", html)


class OpenApiContractTests(unittest.TestCase):
    def test_openapi_documents_ai_analysis(self):
        text = (PROJECT_ROOT / "openapi.yaml").read_text(encoding="utf-8")
        self.assertIn("ai_analysis:", text)
        self.assertIn("AiAnalysis:", text)
        self.assertIn(
            "enum: [available, model_unavailable, insufficient_code, syntax_error, unsupported_language]",
            text,
        )
        self.assertIn("estimated_ai_ratio", text)
        self.assertIn("conditional_ai_ratio", text)


class EndToEndBudgetTests(unittest.TestCase):
    """Real worker + API round trip stays inside the 4 s analysis budget."""

    def setUp(self):
        self.app = create_app()
        self.client = self.app.test_client()

    def tearDown(self):
        clear_predictor_cache()

    def test_empty_file_is_insufficient_code_without_loading_model(self):
        response = self.client.post(
            REPORTS, data={"file": (io.BytesIO(b""), "empty.py")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["ai_analysis"]["status"], STATUS_INSUFFICIENT_CODE
        )
        self.assertIsNone(response.json["ai_analysis"]["ai_probability"])

    def test_real_worker_with_override_predictor_under_four_seconds(self):
        predictor = _FakePredictor(available_analysis())
        self.app.config["AI_PREDICTOR"] = predictor
        start = time.perf_counter()
        response = self.client.post(
            REPORTS, data={"file": (io.BytesIO(MULTILINE_SOURCE), "lab.py")}
        )
        elapsed = time.perf_counter() - start
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["ai_analysis"]["status"], STATUS_AVAILABLE)
        self.assertLess(elapsed, 4.0)
        # The real worker computed features and significant lines.
        features, significant_lines = predictor.calls[0]
        self.assertEqual(set(features), set(schema.FEATURE_NAMES))
        self.assertEqual(
            significant_lines, count_significant_lines(decode_source(MULTILINE_SOURCE))
        )


if __name__ == "__main__":
    unittest.main()

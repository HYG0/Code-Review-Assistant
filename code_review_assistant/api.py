import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .ml import schema as ml_schema
from .ml.schema import MIN_SIGNIFICANT_LINES
from .service import MAX_FILE_BYTES, FileTooLarge, InputError, analyze_submission

#: Production model directory (``models/`` in the project root) or the
#: ``CODE_REVIEW_ML_MODEL_DIR`` environment override. Loading is lazy.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

#: ``ai_analysis.status`` values agreed with the product contract.
STATUS_AVAILABLE = "available"
STATUS_MODEL_UNAVAILABLE = "model_unavailable"
STATUS_INSUFFICIENT_CODE = "insufficient_code"
STATUS_SYNTAX_ERROR = "syntax_error"
STATUS_UNSUPPORTED_LANGUAGE = "unsupported_language"
AI_ANALYSIS_STATUSES = frozenset(
    {
        STATUS_AVAILABLE,
        STATUS_MODEL_UNAVAILABLE,
        STATUS_INSUFFICIENT_CODE,
        STATUS_SYNTAX_ERROR,
        STATUS_UNSUPPORTED_LANGUAGE,
    }
)


def model_dir() -> Path:
    """Configured model directory: env override or the project ``models/``."""
    configured = os.environ.get("CODE_REVIEW_ML_MODEL_DIR", "").strip()
    return Path(configured) if configured else DEFAULT_MODEL_DIR


@lru_cache(maxsize=1)
def _default_predictor():
    """Load the production predictor lazily, once per process.

    The import is intentionally deferred: ``ml.predictor`` pulls in
    scikit-learn/numpy/joblib, and the API must stay importable (and the
    static report must work) even if those are unavailable at import time.
    """
    from .ml.predictor import load_predictor

    return load_predictor(model_dir())


def clear_predictor_cache() -> None:
    """Forget the cached production predictor (tests / model hot-swap)."""
    _default_predictor.cache_clear()


def _app_predictor(app: Flask):
    override = app.config.get("AI_PREDICTOR")
    if override is not None:
        return override
    return _default_predictor()


def _unavailable_analysis(status: str) -> dict:
    return {
        "status": status,
        "ai_probability": None,
        "conditional_ai_ratio": None,
        "estimated_ai_ratio": None,
        "model_version": None,
    }


def _unit_interval(value, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return value


def _normalise_analysis(result) -> dict:
    """Validate a predictor result into the exact ``ai_analysis`` JSON shape."""
    if isinstance(result, dict):
        data = dict(result)
    elif hasattr(result, "as_dict"):
        data = result.as_dict()
    else:
        data = dict(result)

    status = data.get("status")
    if status not in AI_ANALYSIS_STATUSES:
        raise ValueError(f"unknown ai_analysis status: {status!r}")
    probability = _unit_interval(data.get("ai_probability"), "ai_probability")
    conditional = _unit_interval(
        data.get("conditional_ai_ratio"), "conditional_ai_ratio"
    )
    estimated = _unit_interval(data.get("estimated_ai_ratio"), "estimated_ai_ratio")
    version = data.get("model_version")
    if version is not None and not isinstance(version, str):
        raise ValueError("model_version must be a string or null")

    numbers = (probability, conditional, estimated)
    if status == STATUS_AVAILABLE:
        if any(value is None for value in numbers):
            raise ValueError("an available analysis requires all numeric estimates")
    elif any(value is not None for value in numbers):
        raise ValueError(f"status {status!r} must not carry numeric estimates")

    return {
        "status": status,
        "ai_probability": probability,
        "conditional_ai_ratio": conditional,
        "estimated_ai_ratio": estimated,
        "model_version": version,
    }


def _build_ai_analysis(app: Flask, report: dict, analysis: dict) -> dict:
    """Build the ``ai_analysis`` block; never lets ML failures break the report."""
    if not report.get("syntax_ok"):
        return _unavailable_analysis(STATUS_SYNTAX_ERROR)

    features = analysis.get("features")
    if not isinstance(features, dict):
        app.logger.warning("ML features unavailable; static report returned")
        return _unavailable_analysis(STATUS_MODEL_UNAVAILABLE)

    feature_schema_version = analysis.get("feature_schema_version")
    if feature_schema_version is not None and (
        feature_schema_version != ml_schema.FEATURE_SCHEMA_VERSION
    ):
        app.logger.warning("ML feature schema version mismatch")
        return _unavailable_analysis(STATUS_MODEL_UNAVAILABLE)
    feature_schema_hash = analysis.get("feature_schema_hash")
    if feature_schema_hash is not None and feature_schema_hash != ml_schema.schema_hash():
        app.logger.warning("ML feature schema hash mismatch")
        return _unavailable_analysis(STATUS_MODEL_UNAVAILABLE)

    significant_lines = analysis.get("significant_lines")
    if isinstance(significant_lines, int) and not isinstance(significant_lines, bool):
        if significant_lines < MIN_SIGNIFICANT_LINES:
            return _unavailable_analysis(STATUS_INSUFFICIENT_CODE)
    else:
        significant_lines = None

    try:
        predictor = _app_predictor(app)
        result = predictor.predict(features, significant_lines=significant_lines)
        return _normalise_analysis(result)
    except Exception as error:  # noqa: BLE001 - ML degradation must stay fail-open
        app.logger.warning("ML prediction failed (%s)", type(error).__name__)
        return _unavailable_analysis(STATUS_MODEL_UNAVAILABLE)


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=MAX_FILE_BYTES + 64 * 1024, MAX_FORM_PARTS=8)
    app.json.ensure_ascii = False

    def error_response(status: int, code: str, message: str):
        return jsonify(error={"code": code, "message": message}), status

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        if error.code == 413:
            return error_response(
                413,
                "upload_too_large",
                "Файл превышает лимит 100 КиБ или запрос слишком большой.",
            )
        if error.code == 500:
            return error_response(
                500, "analysis_failed", "Не удалось выполнить анализ. Повторите запрос."
            )
        response = error.get_response()
        response.set_data(app.json.dumps(error_payload(error)))
        response.mimetype = "application/json"
        return response

    @app.post("/api/v1/reports")
    def create_report():
        if request.mimetype != "multipart/form-data":
            return error_response(
                415,
                "unsupported_media_type",
                "Передайте файл в запросе multipart/form-data.",
            )
        files = list(request.files.items(multi=True))
        if len(files) != 1 or files[0][0] != "file" or not files[0][1].filename:
            return error_response(
                400, "invalid_upload", "Передайте один Python-файл в поле file."
            )

        upload = files[0][1]
        filename = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
        try:
            analysis = analyze_submission(
                filename, upload.stream.read(MAX_FILE_BYTES + 1)
            )
        except FileTooLarge as error:
            return error_response(413, "file_too_large", str(error))
        except InputError as error:
            return error_response(400, "invalid_file", str(error))
        except subprocess.TimeoutExpired:
            app.logger.warning("Static analysis timed out")
            return error_response(
                503,
                "analysis_timeout",
                "Не удалось завершить анализ вовремя. Повторите запрос.",
            )

        report = analysis["report"]
        findings = report["findings"]
        reasons = []
        if not report["syntax_ok"]:
            reasons.append("syntax_error")
        elif findings:
            reasons.append("style_violations")

        response = jsonify(
            filename=filename,
            syntax={"valid": report["syntax_ok"]},
            metrics={
                "functions": report["functions"],
                "maintainability_index": report["maintainability"],
            },
            findings=findings,
            manual_review={"required": bool(reasons), "reasons": reasons},
            ai_analysis=_build_ai_analysis(app, report, analysis),
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


def error_payload(error: HTTPException) -> dict:
    messages = {
        400: ("invalid_request", "Проверьте формат запроса."),
        404: ("not_found", "Маршрут API не найден."),
        405: ("method_not_allowed", "Этот HTTP-метод для маршрута не поддерживается."),
    }
    code, message = messages.get(
        error.code, ("http_error", "Не удалось обработать запрос.")
    )
    return {"error": {"code": code, "message": message}}

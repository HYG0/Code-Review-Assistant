import subprocess

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .service import MAX_FILE_BYTES, FileTooLarge, InputError, analyze_submission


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
            report = analyze_submission(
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

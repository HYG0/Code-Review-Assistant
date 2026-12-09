import math
import re
from html import escape, unescape

TELEGRAM_TEXT_LIMIT = 4096
HTML_TAGS = re.compile(r"</?(?:b|code|i)>")
MARKDOWN_SPECIAL = re.compile(r"([\\`*_[\]~|])")

AI_SECTION_TITLE = "ML-анализ авторства"
AI_DISCLAIMER = (
    "Результаты являются статистическими оценками "
    "и не доказывают использование ИИ."
)
AI_STATUS_REASONS = {
    "model_unavailable": "модель недоступна",
    "insufficient_code": "слишком мало кода",
    "syntax_error": "синтаксическая ошибка",
    "unsupported_language": "неподдерживаемый язык",
}


def single_line(value):
    return " ".join(str(value).splitlines())


def html_text(value):
    return escape(single_line(value), quote=False)


def markdown_text(value):
    return MARKDOWN_SPECIAL.sub(r"\\\1", html_text(value))


def sorted_findings(report):
    return sorted(
        report["findings"],
        key=lambda finding: (
            finding["line"] is None,
            finding["line"] or 0,
            finding["column"] or 0,
            finding["code"],
        ),
    )


def location_text(finding):
    line = finding["line"]
    if line is None:
        return ""
    column = finding["column"]
    location = (
        f"Строка {line}" if column is None else f"Строка {line}, столбец {column}"
    )
    return f"{location} · "


def syntax_status(report):
    return (
        "✅ Синтаксис корректен"
        if report["syntax"]["valid"]
        else "❌ Обнаружена синтаксическая ошибка"
    )


def review_status(report):
    review = report["manual_review"]
    if not review["required"]:
        return "Ручная проверка · отметок нет"
    if "syntax_error" in review["reasons"]:
        return "⚠️ Ручная проверка · синтаксическая ошибка"
    if "style_violations" in review["reasons"]:
        return f"⚠️ Ручная проверка · замечаний по оформлению: {len(report['findings'])}"
    return "⚠️ Требуется ручная проверка"


def maintainability_text(report):
    index = report["metrics"]["maintainability_index"]
    return "недоступен" if index is None else f"{index:g} из 100"


# ---------------------------------------------------------------------------
# ML section (``ai_analysis``; absent in reports from an older server)
# ---------------------------------------------------------------------------
def percent_text(value):
    return f"{round(value * 100)}%"


def _fraction(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def ai_analysis_dict(report):
    analysis = report.get("ai_analysis")
    return analysis if isinstance(analysis, dict) else None


def ai_model_version(ai):
    version = ai.get("model_version")
    if isinstance(version, str) and version.strip():
        return version
    return None


def ai_html_lines(report):
    """HTML lines for the ML section, or ``[]`` when there is no analysis."""
    ai = ai_analysis_dict(report)
    if ai is None:
        return []
    lines = [f"<b>{AI_SECTION_TITLE}</b>"]
    probability = ai.get("ai_probability")
    estimated = ai.get("estimated_ai_ratio")
    if ai.get("status") == "available" and _fraction(probability) and _fraction(estimated):
        lines.append(f"Вероятность присутствия AI-кода: {percent_text(probability)}")
        lines.append(f"Предполагаемая доля AI-кода: {percent_text(estimated)}")
        version = ai_model_version(ai)
        lines.append(
            "Версия модели: " + (html_text(version) if version else "не указана")
        )
        lines.append(f"<i>{html_text(AI_DISCLAIMER)}</i>")
    else:
        reason = AI_STATUS_REASONS.get(ai.get("status"), "причина неизвестна")
        lines.append(f"ML-оценка недоступна ({reason}).")
    return lines


def ai_markdown_lines(report):
    """Markdown lines for the ML section, or ``[]`` when there is no analysis."""
    ai = ai_analysis_dict(report)
    if ai is None:
        return []
    lines = ["", f"## {AI_SECTION_TITLE}", ""]
    probability = ai.get("ai_probability")
    estimated = ai.get("estimated_ai_ratio")
    if ai.get("status") == "available" and _fraction(probability) and _fraction(estimated):
        lines.append(
            f"- **Вероятность присутствия AI-кода:** {percent_text(probability)}"
        )
        lines.append(f"- **Предполагаемая доля AI-кода:** {percent_text(estimated)}")
        version = ai_model_version(ai)
        lines.append(
            "- **Версия модели:** "
            + (markdown_text(version) if version else "не указана")
        )
        lines.extend(("", f"*{markdown_text(AI_DISCLAIMER)}*"))
    else:
        reason = AI_STATUS_REASONS.get(ai.get("status"), "причина неизвестна")
        lines.append(f"- ML-оценка недоступна ({markdown_text(reason)}).")
    return lines


def html_overview(report, *, compact=False):
    filename = single_line(report["filename"])
    if compact and len(filename) > 120:
        filename = filename[:119] + "…"
    return [
        f"<b>Отчёт по</b> <code>{html_text(filename)}</code>",
        syntax_status(report),
        review_status(report),
        f"Индекс поддерживаемости — {maintainability_text(report)}",
    ]


def html_report(report):
    lines = html_overview(report)
    ai_lines = ai_html_lines(report)
    if ai_lines:
        lines.extend(("", *ai_lines))
    lines.extend(("", "<b>Замечания</b>"))
    findings = sorted_findings(report)
    if not findings:
        lines.append("Замечаний нет.")
    for index, finding in enumerate(findings):
        if index:
            lines.append("")
        lines.append(
            f"{location_text(finding)}<code>{html_text(finding['code'])}</code>"
            f" — {html_text(finding['description'])}"
        )
        if finding["detail"]:
            lines.append(html_text(finding["detail"]))
        if finding["recommendation"]:
            lines.append(f"<i>Рекомендация:</i> {html_text(finding['recommendation'])}")

    lines.extend(("", "<b>Функции</b>"))
    functions = report["metrics"]["functions"]
    if functions is None:
        lines.append("Метрики функций недоступны.")
    elif not functions:
        lines.append("Функций в файле нет.")
    else:
        for index, function in enumerate(functions):
            if index:
                lines.append("")
            lines.extend(
                (
                    f"<code>{html_text(function['name'])}</code> · строка {function['line']}",
                    f"• Цикломатическая сложность — {function['complexity']}",
                    f"• Длина — {function['length']} стр.",
                    f"• Вложенность — {function['nesting']}",
                )
            )
    return "\n".join(lines)


def markdown_report(report):
    filename = markdown_text(report["filename"])
    lines = [
        "# Отчёт статического анализа",
        "",
        f"**Файл:** {filename}",
        "",
        f"- {syntax_status(report)}",
        f"- {review_status(report)}",
        f"- **Индекс поддерживаемости:** {maintainability_text(report)}",
    ]
    lines.extend(ai_markdown_lines(report))
    lines.extend(("", "## Замечания", ""))
    findings = sorted_findings(report)
    if not findings:
        lines.append("Замечаний нет.")
    for finding in findings:
        lines.append(
            f"- {location_text(finding)}{markdown_text(finding['code'])}"
            f" — {markdown_text(finding['description'])}"
        )
        if finding["detail"]:
            lines.append(f"  - Подробности: {markdown_text(finding['detail'])}")
        if finding["recommendation"]:
            lines.append(
                f"  - **Рекомендация:** {markdown_text(finding['recommendation'])}"
            )
    lines.extend(("", "## Функции", ""))
    functions = report["metrics"]["functions"]
    if functions is None:
        lines.append("Метрики функций недоступны.")
    elif not functions:
        lines.append("Функций в файле нет.")
    else:
        lines.extend(
            (
                "| Функция | Строка | Сложность | Длина, стр. | Вложенность |",
                "| --- | ---: | ---: | ---: | ---: |",
            )
        )
        for function in functions:
            lines.append(
                f"| {markdown_text(function['name'])} | {function['line']}"
                f" | {function['complexity']} | {function['length']} | {function['nesting']} |"
            )
    return "\n".join(lines) + "\n"


def prepare_reply(report):
    text = html_report(report)
    visible_text = unescape(HTML_TAGS.sub("", text))
    if len(visible_text.encode("utf-16-le")) // 2 <= TELEGRAM_TEXT_LIMIT:
        return text, None
    summary = html_overview(report, compact=True)
    ai_lines = ai_html_lines(report)
    if ai_lines:
        summary.extend(("", *ai_lines))
    summary.extend(("", "Полный отчёт — в файле <code>report.md</code>."))
    return "\n".join(summary), markdown_report(report)

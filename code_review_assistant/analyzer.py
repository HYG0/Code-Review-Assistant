import ast
import io
import json
import subprocess
import sys
import tokenize
import warnings
from dataclasses import dataclass

from radon.complexity import cc_visit_ast
from radon.metrics import mi_visit

STYLE_RULES = {
    "E401": (
        "Несколько импортов на одной строке",
        "Поместите каждый импорт на отдельную строку.",
    ),
    "E402": ("Импорт после других инструкций", "Перенесите импорт в начало файла."),
    "E501": (
        "Строка превышает 79 символов",
        "Разбейте выражение или комментарий на несколько строк.",
    ),
    "N801": (
        "Имя класса не соответствует CapWords",
        "Назовите класс в стиле CapWords, например LabResult.",
    ),
    "N802": (
        "Имя функции содержит прописные буквы",
        "Используйте строчные буквы и подчёркивания в имени функции.",
    ),
    "N803": (
        "Имя аргумента содержит прописные буквы",
        "Используйте строчные буквы и подчёркивания в имени аргумента.",
    ),
    "N806": (
        "Имя локальной переменной содержит прописные буквы",
        "Используйте строчные буквы и подчёркивания в имени переменной.",
    ),
    "W191": (
        "Для отступа использован символ табуляции",
        "Используйте пробелы для отступов.",
    ),
}

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
LEXICAL_SCOPES = (*FUNCTIONS, ast.ClassDef, ast.Lambda)
CONTROL_FLOW = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


@dataclass(frozen=True)
class Finding:
    code: str
    description: str
    line: int | None
    column: int | None
    recommendation: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class FunctionMetrics:
    name: str
    line: int
    complexity: int
    length: int
    nesting: int


@dataclass(frozen=True)
class Report:
    syntax_ok: bool
    findings: list[Finding]
    functions: list[FunctionMetrics] | None = None
    maintainability: float | None = None


class InvalidSource(ValueError):
    """The source is not a readable Python text file."""


def decode_source(content: bytes) -> str:
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(content).readline)
        return content.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
    except (SyntaxError, LookupError, UnicodeError) as error:
        raise InvalidSource(
            "Не удалось прочитать файл. Сохраните код в UTF-8 и повторите загрузку."
        ) from error


def nesting_depth(function: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    maximum = 0
    pending = [(statement, 0) for statement in function.body]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, LEXICAL_SCOPES):
            continue
        if isinstance(node, CONTROL_FLOW):
            depth += 1
            maximum = max(maximum, depth)
        if isinstance(node, ast.If):
            pending.extend((child, depth) for child in node.body)
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                alternative = node.orelse[0]
                # elif has the same indentation as if. An if inside else does not.
                if alternative.col_offset == node.col_offset:
                    pending.append((alternative, depth - 1))
                    continue
            pending.extend((child, depth) for child in node.orelse)
        else:
            pending.extend((child, depth) for child in ast.iter_child_nodes(node))
    return maximum


def style_findings(source: str) -> list[Finding]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--no-cache",
            "--ignore-noqa",
            "--output-format=json",
            "--target-version=py312",
            "--line-length=79",
            "--select",
            ",".join(STYLE_RULES),
            "--stdin-filename=submission.py",
            "-",
        ],
        input=source.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"Ruff returned exit code {result.returncode}")
    findings = []
    for diagnostic in json.loads(result.stdout):
        code = diagnostic["code"]
        if code not in STYLE_RULES:
            raise RuntimeError(
                "Ruff returned a diagnostic outside the configured style rules"
            )
        description, recommendation = STYLE_RULES[code]
        location = diagnostic["location"]
        findings.append(
            Finding(
                code, description, location["row"], location["column"], recommendation
            )
        )
    return findings


def analyze_with_tree(content: bytes) -> tuple[Report, ast.Module | None]:
    """Run the static analysis and also return the parsed AST tree.

    The tree is returned only when the analyzer accepts the source
    (``report.syntax_ok``); on a syntax/compile error the result is
    ``(Report(syntax_ok=False, ...), None)`` and the existing SYNTAX finding is
    preserved. Callers that need the tree (the ML feature extractor) avoid a
    second ``ast.parse``; callers that do not need it keep using ``analyze()``.
    """
    source = decode_source(content)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename="submission.py", feature_version=(3, 12))
            # Compile validates scope-level syntax. The resulting code object is discarded.
            compile(tree, "submission.py", "exec")
    except SyntaxError as error:
        finding = Finding(
            "SYNTAX",
            "Синтаксическая ошибка",
            error.lineno if error.lineno and error.lineno > 0 else None,
            error.offset if error.offset and error.offset > 0 else None,
            detail=error.msg,
        )
        return Report(syntax_ok=False, findings=[finding]), None

    functions = []
    for node in ast.walk(tree):
        if not isinstance(node, FUNCTIONS):
            continue
        first_line = min(
            [node.lineno, *(decorator.lineno for decorator in node.decorator_list)]
        )
        functions.append(
            FunctionMetrics(
                name=node.name,
                line=node.lineno,
                complexity=cc_visit_ast(node)[0].complexity,
                length=node.end_lineno - first_line + 1,
                nesting=nesting_depth(node),
            )
        )

    report = Report(
        syntax_ok=True,
        findings=style_findings(source),
        functions=sorted(functions, key=lambda item: item.line),
        maintainability=round(mi_visit(source, multi=False), 1),
    )
    return report, tree


def analyze(content: bytes) -> Report:
    """Backwards-compatible entry point returning only the report."""
    return analyze_with_tree(content)[0]

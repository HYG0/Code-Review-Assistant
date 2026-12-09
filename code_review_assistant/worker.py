import json
import math
import sys
from dataclasses import asdict

from .analyzer import InvalidSource, analyze_with_tree, decode_source
from .ml import schema
from .ml.features import count_significant_lines, extract_features


def _json_features(features: dict[str, float]) -> dict[str, float | None]:
    """Convert the extractor vector to strict JSON values (NaN/inf -> null)."""
    return {
        name: None if not math.isfinite(value) else float(value)
        for name, value in features.items()
    }


def _analysis_payload(content: bytes) -> dict:
    """Static report plus ML features for one submission.

    The static report is always present. ML features are best effort: any
    extractor failure degrades to ``features: null`` (reported on stderr) and
    never changes the exit code, so the API can still return the static report.
    """
    report, tree = analyze_with_tree(content)
    payload = {"report": asdict(report)}

    source = decode_source(content)
    payload["significant_lines"] = count_significant_lines(source)
    try:
        features = extract_features(source, tree, report)
    except Exception as error:  # noqa: BLE001 - ML must never break the report
        print(
            f"ML feature extraction failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        payload["features"] = None
    else:
        payload["features"] = _json_features(features)

    payload["feature_schema_version"] = schema.FEATURE_SCHEMA_VERSION
    payload["feature_schema_hash"] = schema.schema_hash()
    return payload


def main() -> None:
    try:
        payload = _analysis_payload(sys.stdin.buffer.read())
    except (InvalidSource, RecursionError) as error:
        if isinstance(error, RecursionError):
            message = "Файл содержит слишком глубоко вложенные конструкции для анализа."
        else:
            message = str(error)
        payload = {"input_error": message}
    print(json.dumps(payload))


if __name__ == "__main__":
    main()

import json
import sys
from dataclasses import asdict

from .analyzer import InvalidSource, analyze


def main() -> None:
    try:
        report = analyze(sys.stdin.buffer.read())
    except (InvalidSource, RecursionError) as error:
        if isinstance(error, RecursionError):
            message = "Файл содержит слишком глубоко вложенные конструкции для анализа."
        else:
            message = str(error)
        payload = {"input_error": message}
    else:
        payload = {"report": asdict(report)}
    print(json.dumps(payload))


if __name__ == "__main__":
    main()

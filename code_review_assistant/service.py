import json
import os
import signal
import subprocess
import sys

MAX_FILE_BYTES = 100 * 1024
ANALYSIS_TIMEOUT = 4


class InputError(ValueError):
    """The submitted file does not satisfy the upload requirements."""


class FileTooLarge(InputError):
    """The submitted file exceeds the maximum size."""


def analyze_submission(filename: str, content: bytes) -> dict:
    if not filename or not filename.lower().endswith(".py"):
        raise InputError("Выберите исходный файл с расширением .py.")
    if len(content) > MAX_FILE_BYTES:
        raise FileTooLarge(
            "Файл превышает лимит 100 КиБ. Выберите файл меньшего размера."
        )

    with subprocess.Popen(
        [sys.executable, "-m", "code_review_assistant.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=os.name == "posix",
    ) as worker:
        try:
            stdout, _ = worker.communicate(input=content, timeout=ANALYSIS_TIMEOUT)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                worker.kill()
            worker.communicate()
            raise

    if worker.returncode != 0:
        raise RuntimeError(f"Analysis worker returned exit code {worker.returncode}")
    result = json.loads(stdout)
    if "input_error" in result:
        raise InputError(result["input_error"])
    return result["report"]

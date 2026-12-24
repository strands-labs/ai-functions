"""The guard of ``conftest.py`` that keeps every JIT test, and every process a test starts, off AWS."""

import subprocess
import sys


def test_process_test_starts_finds_no_aws_credentials() -> None:
    found = subprocess.run(
        [sys.executable, "-c", "import boto3; print(boto3.Session().get_credentials() is None)"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert found.stdout.strip() == "True", "a process a test starts can't sign an AWS call"

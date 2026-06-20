import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def benchmark_log():
    path = Path("benchmarks.jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)

    with path.open("a") as f:
        yield f

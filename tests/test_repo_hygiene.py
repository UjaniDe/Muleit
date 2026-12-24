import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DATA_SUFFIXES = {".parquet", ".csv", ".zip"}


def is_forbidden(path: str) -> bool:
    file = PurePosixPath(path)
    return (
        file.suffix.lower() in DATA_SUFFIXES
        or file.name == "kaggle.json"
        or file.name.startswith(".env")
        or file.parts[0] == "data"
    )


def test_forbidden_paths_are_recognised():
    for path in ["data/x.txt", "a/b.parquet", "x.CSV", "kaggle.json", "web/.env.local"]:
        assert is_forbidden(path), path
    for path in ["src/muleit/data/rbih.py", "SPEC.md", "tests/data/test_rbih.py"]:
        assert not is_forbidden(path), path


def test_no_data_or_secret_files_are_tracked():
    # .gitignore alone is not enough: `git add -f` bypasses it.
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.split("\0")
    tracked = [path for path in tracked if path]
    assert tracked, "git listed no files, so this check proved nothing"
    assert [path for path in tracked if is_forbidden(path)] == []

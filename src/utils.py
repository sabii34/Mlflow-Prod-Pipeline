import subprocess

def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def get_dvc_data_version() -> str:
    """
    Hash the DVC pointer file. This changes whenever the dataset tracked by DVC changes.
    """
    try:
        return subprocess.check_output(["git", "hash-object", "data/raw.dvc"]).decode().strip()
    except Exception:
        return "unknown"

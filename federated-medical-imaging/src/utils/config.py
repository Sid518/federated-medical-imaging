from pathlib import Path
import yaml

def load_config(path: str) -> dict:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path_obj.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

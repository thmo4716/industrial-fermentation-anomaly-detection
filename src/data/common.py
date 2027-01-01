from pathlib import Path
import yaml

def load_config(config_path="config/project_config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def resolve_path(path_string):
    return Path(path_string).expanduser().resolve()

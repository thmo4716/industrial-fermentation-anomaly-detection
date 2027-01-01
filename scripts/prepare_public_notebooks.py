"""Create a separate set of unexecuted notebook copies; original files are untouched.
Review the resulting markdown, code, metadata and attachments for sensitive data.
"""
from pathlib import Path
import argparse, json, shutil, tempfile

def clean(source: Path, dest: Path):
    source, dest = source.resolve(), dest.resolve()
    if not source.is_dir() or dest.exists() or dest == source or source in dest.parents or dest in source.parents:
        raise ValueError("Provide an existing source directory and a new separate destination.")
    files = sorted(p for p in source.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    if not files:
        raise ValueError("No notebooks found.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".public-notebooks-", dir=dest.parent))
    try:
        for path in files:
            nb = json.loads(path.read_text(encoding="utf-8"))
            if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
                raise ValueError(f"Unexpected notebook format: {path.name}")
            for c in nb["cells"]:
                if c.get("cell_type") == "code":
                    c["outputs"] = []
                    c["execution_count"] = None
                c.get("metadata", {}).pop("execution", None)
            nb.get("metadata", {}).pop("widgets", None)
            out = stage/path.relative_to(source)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n",encoding="utf-8")
        stage.rename(dest)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(f"Created {len(files)} output-cleared notebook copies in {dest}. Review all source cells/attachments and metadata before publication.")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a=p.parse_args()
    clean(a.source,a.dest)

from pathlib import Path

def test_required_project_files_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "README.md").exists()
    assert (root / "config/project_config.yaml").exists()
    assert (root / "src/data/inspect_dataset.py").exists()
    assert (root / "src/data/prepare_process_data.py").exists()
    assert (root / "notebooks/01_data_exploration.ipynb").exists()

"""Write the owner-provided Freehand Breast US dataset README for each export."""
from pathlib import Path

TEMPLATE = Path(__file__).with_name("dataset_readme_template.md")


def write_readme(root):
    """Copy the shared dataset description; totals describe the whole collection."""
    meta = Path(root) / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "README.md").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")

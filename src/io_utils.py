"""Write pipeline artifacts to their configured locations."""
from pathlib import Path
import json


def save_table(table, path, *, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index)
    return path


def save_text(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value), encoding="utf-8")
    return path


def save_json(value, path):
    return save_text(json.dumps(value, indent=2, default=str), path)


def save_figure(figure, path):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path

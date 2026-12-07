"""Write reproducible experiment tables, metadata, and figures."""

import json

import matplotlib.pyplot as plt


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_table(frame, path, index=False):
    frame.to_csv(path, index=index, encoding="utf-8-sig", float_format="%.8g")


def save_figure(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

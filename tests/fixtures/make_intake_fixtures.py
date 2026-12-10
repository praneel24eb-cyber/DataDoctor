"""Regenerate tests/fixtures/intake/ (small, deterministic). Run: python tests/fixtures/make_intake_fixtures.py

Each file isolates one intake situation. district_land_metrics.csv is a real file and is not generated here.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "intake"
TOPICS = {
    "finance": "bank shares profit market investor loan budget earnings bond inflation dividend revenue".split(),
    "health": "doctor patient vaccine clinic therapy nurse diet hospital symptom trial medicine fitness".split(),
    "sport": "match goal coach league season striker tournament referee stadium medal training final".split(),
}
FILLER = "the a new report says this week after many people local plan".split()


def texts(n: int, classes=("finance", "health", "sport"), seed: int = 1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        c = classes[i % len(classes)]
        words = list(rng.choice(TOPICS[c], size=8)) + list(rng.choice(FILLER, size=3))
        rng.shuffle(words)
        rows.append((" ".join(words).capitalize() + f" ({i}).", c))
    return rows


def frame(n: int = 90, seed: int = 1) -> pd.DataFrame:
    return pd.DataFrame(texts(n, seed=seed), columns=["text", "label"])


def write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.write_bytes(text.encode(encoding))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = frame()
    rng = np.random.default_rng(7)

    base.to_csv(OUT / "comma_utf8.csv", index=False)
    write_text(OUT / "semicolon.csv", base.to_csv(index=False, sep=";"))
    accented = base.copy()
    accented.loc[0, "text"] = "Café résumé naïve façade: the bank said so (0)."
    accented.loc[1, "text"] = "Señor Müller visited the clinic (1)."
    write_text(OUT / "latin1.csv", accented.to_csv(index=False), "latin-1")
    write_text(OUT / "cp1252.csv", accented.to_csv(index=False).replace("Müller", "Müller – “quoted”"), "cp1252")
    write_text(OUT / "utf8_bom.csv", base.to_csv(index=False), "utf-8-sig")

    multi = base.copy()
    multi.loc[3, "text"] = "First line of a review\nsecond line, with a comma\n\"quoted\" third line (3)."
    multi.loc[10, "text"] = "Line one\r\nline two (10)."
    multi.to_csv(OUT / "quoted_multiline.csv", index=False)

    base.to_csv(OUT / "no_header.csv", index=False, header=False)
    base[["label", "text"]].to_csv(OUT / "label_first.csv", index=False)
    num = base.copy()
    num["label"] = num["label"].map({"finance": 0, "health": 1, "sport": 2})
    num.to_csv(OUT / "numeric_labels.csv", index=False)

    extra = base.copy()
    extra.insert(0, "review_id", [f"R{i:04d}" for i in range(len(extra))])
    extra["created_at"] = pd.date_range("2024-01-01", periods=len(extra), freq="D").strftime("%Y-%m-%d")
    extra["source_url"] = [f"https://example.com/post/{i}" for i in range(len(extra))]
    extra.to_csv(OUT / "extra_id_date.csv", index=False)

    variants = base.copy()
    variants["label"] = [
        {"finance": "Finance", "health": "Health", "sport": "Sport"}[l] if (i // 3) % 3 else {"finance": "finance ", "health": "health", "sport": " SPORT"}[l]
        for i, l in enumerate(variants["label"])
    ]
    variants.to_csv(OUT / "label_variants.csv", index=False)

    blank = base.copy()
    blank.loc[blank.index[::10], "label"] = np.where(np.arange(0, len(blank), 10) % 20 == 0, "", None)
    blank.loc[5, "text"] = ""
    blank.to_csv(OUT / "blank_labels.csv", index=False)

    tiny = frame(60)
    tiny.loc[len(tiny)] = ["A lone sample about a rare topic.", "rare"]
    tiny.to_csv(OUT / "tiny_class.csv", index=False)

    single = base.copy()
    single["label"] = "finance"
    single.to_csv(OUT / "single_class.csv", index=False)

    cont = base[["text"]].copy()
    cont["price"] = np.round(rng.normal(120, 35, len(cont)), 2)
    cont.to_csv(OUT / "continuous_target.csv", index=False)

    base[["text"]].to_csv(OUT / "text_only.csv", index=False)

    # Tabular only: an iris-like table (3 species) and a wine-like table with a numeric class code.
    rows = []
    centres = {"setosa": (5.0, 3.4, 1.5, 0.25), "versicolor": (5.9, 2.8, 4.3, 1.3), "virginica": (6.6, 3.0, 5.5, 2.0)}
    for k, (name, c) in enumerate(centres.items()):
        for _ in range(40):
            rows.append([*np.round(rng.normal(c, 0.3), 1), name])
    iris = pd.DataFrame(rows, columns=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]).sample(frac=1, random_state=3)
    iris.to_csv(OUT / "tabular_iris.csv", index=False)
    wine = pd.DataFrame({
        "alcohol": np.round(np.r_[rng.normal(13.7, .5, 40), rng.normal(12.3, .5, 40), rng.normal(13.1, .5, 40)], 2),
        "malic_acid": np.round(np.r_[rng.normal(2.0, .6, 40), rng.normal(1.9, .8, 40), rng.normal(3.3, .9, 40)], 2),
        "colour_intensity": np.round(np.r_[rng.normal(5.5, 1.2, 40), rng.normal(3.1, .9, 40), rng.normal(7.4, 2.2, 40)], 2),
        "region": rng.choice(["north", "south", "east"], 120),
        "class": [1] * 40 + [2] * 40 + [3] * 40,
    }).sample(frac=1, random_state=4)
    wine.to_csv(OUT / "tabular_wine.csv", index=False)

    mixed = base.copy()
    mixed["price"] = np.round(np.where(mixed["label"] == "finance", rng.normal(90, 8, len(mixed)), rng.normal(40, 8, len(mixed))), 2)
    mixed["region"] = rng.choice(["north", "south"], len(mixed))
    mixed.to_csv(OUT / "mixed_text_tabular.csv", index=False)

    base.to_excel(OUT / "excel.xlsx", index=False)
    with (OUT / "records.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in base.to_dict(orient="records"):
            fh.write(json.dumps(r) + "\n")

    img = pd.DataFrame({"image_path": [f"images/cat_{i:03d}.jpg" for i in range(60)], "label": ["cat", "dog", "bird"] * 20})
    img.to_csv(OUT / "image_paths.csv", index=False)
    (OUT / "README.txt").write_text(
        "Small intake fixtures, regenerated by tests/fixtures/make_intake_fixtures.py (bytes matter: .gitattributes keeps them as-is).\n"
        "district_land_metrics.csv is a real 500-row file (not generated).\n", encoding="utf-8")
    print("wrote", len(list(OUT.iterdir())), "files to", OUT)


if __name__ == "__main__":
    main()

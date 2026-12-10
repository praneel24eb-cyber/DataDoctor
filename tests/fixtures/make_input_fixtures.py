"""Regenerate the P2 input fixtures in tests/fixtures/inputs/ (deterministic).

    python tests/fixtures/make_input_fixtures.py

Every labelled fixture holds the same kind of small three-topic corpus in a
different file format, with deliberately varied column names, so tests can
check format detection and column auto-suggestion.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "inputs"
CLASSES = ["sport", "finance", "tech"]
WORDS = {
    "sport": (
        ["The striker", "The goalkeeper", "The coach", "The tennis champion", "The cycling team", "The sprinter", "The captain"],
        ["scored twice in the derby", "won the final in straight sets", "praised the defence", "broke the course record",
         "signed a new contract", "lifted the trophy", "was sent off in the second half"],
        ["on Saturday", "after a long injury layoff", "in front of a sold-out stadium", "despite heavy rain", "at the world championships"],
    ),
    "finance": (
        ["Shares in the bank", "The central bank", "Oil prices", "The retailer", "Bond investors", "The insurer", "Quarterly profits"],
        ["fell after the earnings miss", "raised interest rates again", "climbed on supply worries", "announced a merger",
         "sold government debt", "beat analyst forecasts", "cut its dividend"],
        ["on Monday", "as inflation rose", "amid recession fears", "before the market closed", "according to the annual report"],
    ),
    "tech": (
        ["The new phone", "The startup", "Researchers", "The software update", "The chip maker", "Engineers", "The browser"],
        ["ships with a faster processor", "released an open source model", "patches a security flaw", "unveiled a solid-state battery",
         "tested a quantum prototype", "doubled its cloud capacity", "added end-to-end encryption"],
        ["this week", "at the developer conference", "after months of beta testing", "for older devices", "in a research paper"],
    ),
}


def corpus(n: int, offset: int = 0) -> list[tuple[str, str]]:
    """n (text, label) pairs, round-robin over classes, all texts distinct."""
    rows = []
    for i in range(offset, offset + n):
        label = CLASSES[i % 3]
        subj, verb, tail = WORDS[label]
        k = i // 3
        text = f"{subj[k % 7]} {verb[(k * 3 + 1) % 7]} {tail[(k * 2) % 5]}"
        if k >= 7:
            text += f", report {k}"
        rows.append((text + ".", label))
    return rows


def frame(n: int, text: str = "text", label: str = "label", offset: int = 0) -> pd.DataFrame:
    pairs = corpus(n, offset)
    return pd.DataFrame({text: [t for t, _ in pairs], label: [lab for _, lab in pairs]})


def _freeze_xlsx(path: Path) -> None:
    """Make the workbook byte-stable: fixed zip timestamps and document dates."""
    import re

    with zipfile.ZipFile(path) as src:
        members = [(info.filename, src.read(info)) for info in src.infolist()]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
        for name, data in members:
            if name == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*", rb"\g<1>2026-01-01T00:00:00Z", data)
            dst.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
    path.write_bytes(buf.getvalue())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    df = frame(60)
    df.insert(0, "id", [f"n{i:03d}" for i in range(60)])
    df.to_csv(OUT / "clean.csv", index=False, lineterminator="\n")

    frame(45, "headline", "topic").to_csv(OUT / "semicolon.csv", sep=";", index=False, lineterminator="\n")

    accents = frame(45, "Comment", "Class")
    decorations = ["Café owners in Zürich said", "Señor Müller noted", "The “expert” panel said", "Critics in Bogotá said", "A €50 ticket buyer said"]
    accents["Comment"] = [f"{decorations[i % 5]}: {t}" for i, t in enumerate(accents["Comment"])]
    (OUT / "cp1252_accents.csv").write_bytes(accents.to_csv(index=False, lineterminator="\r\n").encode("cp1252"))  # Windows-style file

    frame(45, "sentence", "tag").to_csv(OUT / "tabbed.tsv", sep="\t", index=False, lineterminator="\n")

    jl = frame(45, "body", "label")
    with open(OUT / "records.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i, row in jl.iterrows():
            fh.write(json.dumps({"uid": 1000 + i, "body": row["body"], "label": row["label"], "source": ["web", "print"][i % 2]}) + "\n")

    js = frame(45, "text", "category")
    (OUT / "records.json").write_text(json.dumps(js.to_dict(orient="records"), indent=1), encoding="utf-8", newline="\n")

    xl = frame(45, "Text", "Label")
    xl["Notes"] = ["ok" if i % 4 else "recheck" for i in range(45)]
    xl.to_excel(OUT / "spreadsheet.xlsx", index=False, engine="openpyxl")
    _freeze_xlsx(OUT / "spreadsheet.xlsx")

    pairs = corpus(45)
    (OUT / "fasttext.txt").write_text("".join(f"__label__{lab} {t}\n" for t, lab in pairs), encoding="utf-8", newline="\n")
    (OUT / "label_text.txt").write_text("".join(f"{lab}\t{t}\n" for t, lab in pairs), encoding="utf-8", newline="\n")
    (OUT / "text_label.txt").write_text("".join(f"{t}\t{lab}\n" for t, lab in pairs), encoding="utf-8", newline="\n")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (t, lab) in enumerate(pairs):
            info = zipfile.ZipInfo(f"news/{lab}/{i:03d}.txt", date_time=(2026, 1, 1, 0, 0, 0))
            zf.writestr(info, t)
    (OUT / "folder_per_class.zip").write_bytes(buf.getvalue())

    un = frame(40, "text", "label").drop(columns=["label"])
    un.loc[[5, 17, 29], "text"] = un.loc[0, "text"]  # exact duplicates for the hygiene scan
    un.insert(0, "id", range(40))
    un.to_csv(OUT / "unlabelled.csv", index=False, lineterminator="\n")

    messy = frame(50)
    messy.insert(0, "id", [f"m{i:03d}" for i in range(50)])
    messy.loc[3, "text"] = ""
    messy.loc[11, "text"] = "   "
    messy.loc[[7, 19, 31], "label"] = None
    messy.loc[23, ["id", "text", "label"]] = [None, None, None]  # completely empty row
    messy.loc[40, "id"] = "m001"  # duplicate id
    messy.loc[44, "label"] = "sport "  # stray whitespace
    messy.loc[47, "text"] = " ".join(["The marathon went on and on through the city streets"] * 45)
    messy.to_csv(OUT / "messy.csv", index=False, lineterminator="\n")

    num = frame(45, "content", "target")
    num["target"] = num["target"].map({c: i for i, c in enumerate(CLASSES)}).astype("float")
    num.loc[[8, 9], "target"] = None
    num.to_csv(OUT / "numeric_labels.csv", index=False, lineterminator="\n")

    # Shaped like the original AG News CSV: no header, every field quoted,
    # "class id","title","description", with the source's literal backslashes.
    ag_rows = []
    for i, (t, lab) in enumerate(corpus(45)):
        subj, verb, _ = WORDS[lab]
        k = i // 3
        title = f"{subj[k % 7]} {verb[(k * 3 + 1) % 7]} (Wire {k})"
        desc = f"WIRE - {t} Analysts said the\\news was widely expected, {k} people familiar with it said."
        ag_rows.append([str(CLASSES.index(lab) + 1), title, desc])
    buf_ag = io.StringIO()
    csv.writer(buf_ag, quoting=csv.QUOTE_ALL, lineterminator="\n").writerows(ag_rows)
    (OUT / "ag_news_style.csv").write_text(buf_ag.getvalue(), encoding="utf-8", newline="\n")

    # Rare classes: "weather" has 1 row (cannot be scored), "culture" has 3
    # (the out-of-fold probe must drop to 3 folds).
    rare = frame(45)
    extra = pd.DataFrame(
        {
            "text": [
                "Heavy snow closed the mountain passes overnight and more is forecast.",
                "The museum opened a retrospective of the painter's early work.",
                "The orchestra premiered a new symphony at the festival.",
                "Critics praised the novel's portrait of a small fishing town.",
            ],
            "label": ["weather", "culture", "culture", "culture"],
        }
    )
    pd.concat([rare, extra], ignore_index=True).to_csv(OUT / "rare_class.csv", index=False, lineterminator="\n")

    sp = frame(60)
    sp["split"] = ["train", "train", "train", "train", "val", "train", "dev", "train", "test", "train"] * 6
    sp.to_csv(OUT / "splits_val_dev.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()

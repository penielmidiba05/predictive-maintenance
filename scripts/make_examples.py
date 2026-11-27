import json
import logging
from pathlib import Path

import pandas as pd

from src.data.labels import make_labels
from src.data.load import FEATURE_SENSORS, load_cmapss
from src.logging_config import setup_logging

logger = logging.getLogger(__name__)
OUT_DIR = Path("examples")


def to_request(rows: pd.DataFrame, unit_id: int) -> dict:
    """Transforme des lignes de données en requête JSON pour /predict."""
    return {
        "unit_id": int(unit_id),
        "cycles": [
            {"cycle": int(row["cycle"]), **{s: float(row[s]) for s in FEATURE_SENSORS}}
            for _, row in rows.iterrows()
        ],
    }


def main(n_cycles: int = 30) -> None:
    setup_logging()
    with open("configs/split_FD001.json", encoding="utf-8") as f:
        unit = json.load(f)["test_units"][0]

    df = make_labels(load_cmapss("train"), horizon=30)
    engine = df[df["unit_id"] == unit].sort_values("cycle")

    healthy = engine.head(n_cycles)
    end = engine.index[engine["RUL"] == 10][0]
    near_failure = engine.loc[:end].tail(n_cycles)

    OUT_DIR.mkdir(exist_ok=True)
    examples = {"request_healthy.json": healthy, "request_near_failure.json": near_failure}
    for filename, rows in examples.items():
        with open(OUT_DIR / filename, "w", encoding="utf-8") as f:
            json.dump(to_request(rows, unit), f, indent=2)
            f.write("\n")
        logger.info(
            "%s : moteur %d, cycles %d à %d",
            filename,
            unit,
            rows["cycle"].min(),
            rows["cycle"].max(),
        )


if __name__ == "__main__":
    main()

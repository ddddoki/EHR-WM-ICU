"""Check aggregate comparisons without loading clinical records."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def close(actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-8):
        raise ValueError((actual, expected))


def check():
    for folder, count in {
        "path-audit": 3, "five-directions": 5, "response": 8,
        "feedback": 8, "triad": 8, "hierarchical": 9,
    }.items():
        files = list((ROOT / folder).glob("*.json"))
        if len(files) != count:
            raise ValueError(folder)
        for path in files:
            json.dumps(load(path), allow_nan=False)

    tasks = {"map": 22789, "delta": 9750, "drop": 9750,
             "risk": 13282, "late": 2865, "recover": 2865}
    for task, n in tasks.items():
        row = load(f"hierarchical/{task}.json")["all"]
        if row["events"] != n:
            raise ValueError(task)
        for arm in ("drug", "recovery", "joint"):
            for ref in ("original", "shared"):
                delta = row[arm]["vs"][ref][0]
                close(row[arm]["score"] - row[ref]["score"], delta)
        if task != "late":
            old = "recovery" if task == "recover" else task
            previous = load(f"triad/{old}_eval.json")
            if task == "map":
                previous = previous["ensemble"]
            close(previous["all"]["original"]["score"], row["original"]["score"])
        print(task, *(round(row[k]["score"], 6) for k in ("original", "shared", "joint")))

    audit = load("hierarchical/audit.json")["all"]
    direct = load("hierarchical/direct.json")["recovery_updated"]["all"]
    # The audit converts to mmHg before subtraction, the direct test after.
    if not math.isclose(audit["hier"]["score"], direct["personal"]["score"], abs_tol=1e-7):
        raise ValueError("Recovery error differs across calculation orders")


if __name__ == "__main__":
    check()

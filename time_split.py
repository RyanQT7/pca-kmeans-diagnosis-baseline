#!/usr/bin/env python3
"""Create the fixed alarm_time train/test split used by both baselines."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_CUTOFF = "2025-10-01 00:00:00"


def parse_alarm_time(value: Any) -> datetime:
    """Parse observed timestamp spellings without timezone conversion."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("alarm_time is missing or not a non-empty string")
    text = " ".join(value.split()).replace("/", "-")
    for candidate in (text, text.replace("T", " ")):
        try:
            parsed = datetime.fromisoformat(candidate)
            if parsed.tzinfo is not None:
                raise ValueError("timezone-bearing alarm_time is not accepted; no conversion is performed")
            return parsed
        except ValueError:
            pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"unsupported alarm_time format: {value!r}")


def load_records(data_root: Path) -> list[dict[str, Any]]:
    roots = [data_root / "data1", data_root / "data2"]
    if not any(root.is_dir() for root in roots):
        roots = [data_root]
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    errors: list[tuple[str, str]] = []
    for root in roots:
        for path in sorted(root.glob("*/*.json")):
            case_id = path.stem
            if case_id in seen:
                raise ValueError(f"duplicate case_id: {case_id}")
            seen.add(case_id)
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"case is not an object: {path}")
            try:
                alarm_time = parse_alarm_time(raw.get("alarm_time"))
            except ValueError as exc:
                errors.append((case_id, str(exc)))
                continue
            mapping = raw.get("link_side_ip_interface_map")
            endpoints = tuple(str(key) for key in mapping) if isinstance(mapping, dict) else ()
            label = raw.get("label")
            if len(endpoints) < 2 or label not in {*endpoints, "fiber"}:
                raise ValueError(f"invalid native endpoint/label contract for {case_id}")
            records.append({"case_id": case_id, "alarm_time": alarm_time, "label": str(label), "endpoints": endpoints})
    if errors:
        sample = "; ".join(f"{case_id}: {reason}" for case_id, reason in errors[:5])
        raise ValueError(f"{len(errors)} case(s) have missing/unparseable alarm_time; examples: {sample}")
    if not records:
        raise ValueError(f"no cases below {data_root}")
    return sorted(records, key=lambda record: record["case_id"])


def write_split(records: list[dict[str, Any]], output_dir: Path, cutoff_text: str) -> None:
    cutoff = parse_alarm_time(cutoff_text)
    train = [record for record in records if record["alarm_time"] < cutoff]
    test = [record for record in records if record["alarm_time"] >= cutoff]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_case_ids.json").write_text(
        json.dumps([record["case_id"] for record in train], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "test_case_ids.json").write_text(
        json.dumps([record["case_id"] for record in test], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "Fixed alarm_time split",
        f"Cutoff: {cutoff_text}",
        "Comparison: alarm_time < cutoff -> Train/Development; alarm_time >= cutoff -> Test",
        "Timestamp handling: source clock preserved; no timezone conversion",
        f"Total cases: {len(records)}",
        f"Train/Development cases: {len(train)}",
        f"Test cases: {len(test)}",
        "",
        "Train/Development labels:",
        str(dict(sorted(Counter(record["label"] for record in train).items()))),
        "Test labels:",
        str(dict(sorted(Counter(record["label"] for record in test).items()))),
        "",
        "Train endpoint pairs:",
        str(dict(sorted(Counter("/".join(record["endpoints"]) for record in train).items()))),
        "Test endpoint pairs:",
        str(dict(sorted(Counter("/".join(record["endpoints"]) for record in test).items()))),
    ]
    (output_dir / "split_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    args = parser.parse_args()
    write_split(load_records(args.data_root), args.output_dir, args.cutoff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

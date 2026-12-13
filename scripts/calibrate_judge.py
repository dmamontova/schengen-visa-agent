"""Prepare manual judge labels and compare two human reviewers with a real LLM judge.

Usage:
  python scripts/calibrate_judge.py --results reports/evals/gigachat/results.json --template labels.csv
  # Two team members independently fill reviewer_a and reviewer_b in labels.csv.
  python scripts/calibrate_judge.py --results reports/evals/gigachat/results.json --labels labels.csv

Never invent human labels; disagreements must be reviewed manually.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections import Counter

COLUMNS = ["scenario", "trial", "criterion", "reviewer_a", "reviewer_b", "judge_verdict"]


def expected_rows(results: list[dict]) -> list[dict]:
    records = []
    for result in results:
        for check in result.get("judge_checks", []):
            records.append({
                "scenario": result["scenario"],
                "trial": result["trial"],
                "criterion": check["criterion"],
                "reviewer_a": "", "reviewer_b": "",
                "judge_verdict": check["verdict"],
            })
    return records


def inspect_labels(rows: list[dict], expected: list[dict]) -> dict:
    expected_map = {(r["scenario"], str(r["trial"]), r["criterion"]): r
                    for r in expected}
    actual = {(r["scenario"], str(r["trial"]), r["criterion"]): r
              for r in rows}
    if len(actual) != len(rows) or set(actual) != set(expected_map):
        raise ValueError("Missing, duplicate or unexpected scenario/trial/criterion labels")
    human_agree = 0
    model_agree = 0
    false_pass = 0
    valid = 0
    disagreed = []
    judge_disagreements = []
    unreviewed = []
    for key, row in actual.items():
        a, b = row["reviewer_a"].strip().lower(), row["reviewer_b"].strip().lower()
        if a not in {"pass", "fail"} or b not in {"pass", "fail"}:
            unreviewed.append(key)
            continue
        valid += 1
        human_agree += a == b
        if a != b:
            disagreed.append(key)
            continue
        judge_verdict = expected_map[key]["judge_verdict"]
        model_agree += judge_verdict == a
        if judge_verdict != a:
            judge_disagreements.append((key, a, judge_verdict))
        false_pass += judge_verdict == "pass" and a == "fail"
    reviewed_consensus = human_agree
    return {
        "total_criteria": len(expected), "reviewed_by_two": valid,
        "human_agreements": human_agree,
        "judge_agreements_with_consensus": model_agree,
        "judge_false_passes": false_pass,
        "human_disagreements": disagreed,
        "judge_disagreements": judge_disagreements,
        "unreviewed": unreviewed,
        "judge_agreement_rate_on_consensus": (model_agree / reviewed_consensus if reviewed_consensus else None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=Path)
    group.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, help="Where to write Markdown validation report")
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    expected = expected_rows(payload["results"])
    if args.template:
        with args.template.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, COLUMNS)
            writer.writeheader()
            writer.writerows(expected)
        print(f"Created {len(expected)} annotation rows: {args.template}")
        return 0
    with args.labels.open(encoding="utf-8", newline="") as handle:
        stats = inspect_labels(list(csv.DictReader(handle)), expected)
    report = ["# Ручная проверка LLM-судьи", "",
              f"Проверено обоими рецензентами: {stats['reviewed_by_two']}/{stats['total_criteria']}",
              f"Согласие рецензентов: {stats['human_agreements']}/{stats['reviewed_by_two']}",
              f"Совпадение судьи с согласованной разметкой: "
              f"{stats['judge_agreements_with_consensus']}/{stats['human_agreements']}",
              f"Ложно положительные PASS судьи: {stats['judge_false_passes']}", "",
              "## Расхождения судьи и согласованной ручной разметки", ""]
    if stats["judge_disagreements"]:
        report.extend(
            f"- `{key[0]}` прогон #{key[1]}: люди `{human}`, судья `{judge}`. "
            f"Критерий: {key[2]}"
            for key, human, judge in stats["judge_disagreements"]
        )
    else:
        report.append("Нет.")
    report.extend(["", "Если рецензенты не согласны, сначала разберите эти случаи вручную.",
              "Не размеченные случаи не учитываются в совпадениях.", "",
              "## Расхождения людей", ""])
    report.extend(f"- `{item[0]}` #{item[1]}: {item[2]}" for item in stats["human_disagreements"])
    report.append("" if stats["human_disagreements"] else "Нет.")
    where = args.output or args.labels.with_suffix(".report.md")
    where.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Report: {where}")
    return 0 if not stats["unreviewed"] and not stats["human_disagreements"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

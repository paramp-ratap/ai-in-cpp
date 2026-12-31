"""Compare saved chat checkpoints on the same terminal conversations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent.parent
INTEGER = re.compile(r"[+-]?\d+")


def matches(reply, expected):
    if INTEGER.fullmatch(expected):
        number = re.fullmatch(r"(?:the answer is\s+)?([+-]?\d+)[.!]?", reply.strip(), re.I)
        return number is not None and int(number[1]) == int(expected)
    return reply.strip().rstrip(".!").casefold() == expected.rstrip(".!").casefold()


def evaluate(checkpoint, executable, cases, show_details, normalize_math, show_summary, tied_options):
    script = "".join("\n".join(case["messages"]) + "\n/reset\n" for case in cases) + "/exit\n"
    run = subprocess.run(
        [str(executable), "chat", str(checkpoint), "--bpe", str(ROOT / "data/synthetic_chat.tiktoken"),
         "--temp", "0", "--tokens", "48", *(["--math"] if normalize_math else []), *tied_options],
        input=script, encoding="utf-8", errors="replace", text=True, capture_output=True, check=True,
    )
    replies = [line.removeprefix("You> Assistant> ") for line in run.stdout.splitlines()
               if line.startswith("You> Assistant> ")]
    if len(replies) != sum(len(case["messages"]) for case in cases):
        raise RuntimeError(f"Unexpected transcript from {checkpoint}:\n{run.stdout}")

    totals = Counter()
    correct = Counter()
    group_totals, group_correct = Counter(), Counter()
    later_totals, later_correct = Counter(), Counter()
    offset = 0
    for case in cases:
        count = len(case["messages"])
        actual = replies[offset:offset + count]
        offset += count
        scored = [(turn, expected, matches(reply, expected))
                  for turn, (reply, expected) in enumerate(zip(actual, case["expected"])) if expected is not None]
        passed = all(match for _, _, match in scored)
        totals[case["kind"]] += 1
        correct[case["kind"]] += int(passed)
        if show_summary:
            arithmetic = all(INTEGER.fullmatch(expected) for _, expected, _ in scored)
            if count == 1:
                group = "Standalone arithmetic" if arithmetic else "Standalone text"
            else:
                group = "Chained arithmetic" if arithmetic else "Conversational follow-ups"
            group_totals[group] += 1
            group_correct[group] += int(passed)
            for turn, _, match in scored:
                if turn > 0:
                    later_totals[group] += 1
                    later_correct[group] += int(match)
        if show_details:
            print(f"{'PASS' if passed else 'MISS'} {case['messages']!r} -> {actual!r}")

    print(checkpoint)
    for kind, count in totals.items():
        print(f"  {kind}: {correct[kind]}/{count}")
    if show_summary:
        print("  Summary (whole conversations):")
        for group, count in group_totals.items():
            print(f"    {group}: {group_correct[group]}/{count}")
        print("  Scored replies after the first turn:")
        for group, count in later_totals.items():
            print(f"    {group}: {later_correct[group]}/{count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--executable", type=Path, default=ROOT / "build/gpt3.exe")
    parser.add_argument("--cases", type=Path, default=ROOT / "data/math_followup_eval.json")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--summary", action="store_true", help="group cases and score later replies separately")
    parser.add_argument("--math", action="store_true", help="normalize math prompts before inference")
    parser.add_argument("--tied-width", type=int, help="verify and fold tied checkpoint channels")
    parser.add_argument("--tied-heads", type=int, help="head count for the folded model")
    args = parser.parse_args()
    if (args.tied_width is None) != (args.tied_heads is None):
        parser.error("--tied-width and --tied-heads must be given together")
    tied_options = [] if args.tied_width is None else [
        "--tied-width", str(args.tied_width), "--tied-heads", str(args.tied_heads),
    ]
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    for path in args.checkpoints:
        evaluate(path, args.executable, cases, args.details, args.math, args.summary, tied_options)

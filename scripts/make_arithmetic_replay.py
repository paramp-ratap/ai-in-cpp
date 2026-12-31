"""Mix arithmetic carry-forward drills with dialogue replay from earlier rounds."""

from collections import Counter
import json
from pathlib import Path
from random import Random
import re

from make_expanded_dialogues import Dialogue, OPS, context_filter, digits


DATA = Path(__file__).resolve().parent.parent / "data"
DIRECT = re.compile(r"Math ([+*/-]) (\d) (\d) (\d) (\d)")
EXPANDED_QUESTION = re.compile(r"Compute (\d+) (plus|minus|times|divided by) (\d+)")
SYMBOL = {"plus": "+", "minus": "-", "times": "*", "divided by": "/"}


def read_blocks(name):
    return (DATA / name).read_text(encoding="ascii").strip().split("\n\n")


def prompts(block):
    return tuple(line[6:] for line in block.splitlines() if line.startswith("User: "))


def held_out_starts():
    cases = json.loads((DATA / "expanded_dialogues_eval.json").read_text(encoding="ascii"))
    starts = set()
    for case in cases:
        first = case["messages"][0]
        direct = EXPANDED_QUESTION.fullmatch(first)
        if direct:
            left, operation, right = direct.groups()
            starts.add(f"Math {SYMBOL[operation]} {digits(int(left))} {digits(int(right))}")
        else:
            starts.add(first)
    return starts


def starting_result(prompt):
    match = DIRECT.fullmatch(prompt)
    operation, a, b, c, d = match.groups()
    left, right = int(a + b), int(c + d)
    if operation == "/":
        assert right and left % right == 0
    return OPS[operation](left, right)


def new_drills(random, anchors, existing, held_out, count):
    fits = context_filter()
    accepted = []
    seen = set(existing)
    for attempt in range(150_000):
        # Include both explicit starting values and answers from earlier arithmetic turns.
        if attempt % 2 == 0:
            initial = random.randrange(0, 81)
            prompt = random.choice((f"Start with {initial}.", f"Start at {initial}."))
        else:
            prompt = random.choice(anchors)
            initial = starting_result(prompt)
        if prompt in held_out:
            continue
        result, previous = initial, initial
        turns = [(prompt, f"{initial}.")]
        for _ in range(random.choice((1, 2, 2))):
            sign = random.choice(("+", "-"))
            amount = random.randrange(1, 26)
            previous, result = result, OPS[sign](result, amount)
            turns.append((f"Math next {sign} {digits(amount)}", f"{result}."))
        if attempt % 4 == 0 and len(turns) == 3:
            question, answer = random.choice((
                ("What was the starting result?", initial),
                ("What was the result before the last step?", previous),
                ("What is the result now?", result),
                ("Undo the last step.", previous),
            ))
            turns.append((question, f"{answer}."))
        example = Dialogue("carry-forward", (), tuple(turns))
        if example.messages in seen or not fits(example):
            continue
        seen.add(example.messages)
        accepted.append(example.text())
        if len(accepted) == count:
            return accepted
    raise ValueError(f"Could only generate {len(accepted):,} new drills")


def main():
    random = Random(2897)
    original = read_blocks("synthetic_dialogues.txt")
    previous = read_blocks("math_followup_dialogues.txt")
    normalized = read_blocks("math_normalized_dialogues.txt")
    expanded = read_blocks("expanded_dialogues.txt")
    held_out = held_out_starts()

    def eligible(block):
        return prompts(block)[0] not in held_out

    old_dialogue = [block for block in original if eligible(block) and not any(
        character.isdigit() for character in prompts(block)[0]
    )]
    old_memory = [block for block in previous if eligible(block) and len(prompts(block)) > 1
                  and not any(character.isdigit() for character in prompts(block)[0])]
    older_replay = (
        [block for block in normalized if eligible(block)]
        + random.sample(old_dialogue, 1400)
        + random.sample(old_memory, min(650, len(old_memory)))
    )

    direct, chained, recall = [], [], []
    for block in expanded:
        messages = prompts(block)
        if not eligible(block):
            continue
        if DIRECT.fullmatch(messages[0]):
            (direct if len(messages) == 1 else chained).append(block)
        else:
            recall.append(block)
    expanded_replay = random.sample(direct, 1300) + random.sample(chained, 2200) + random.sample(recall, 1400)

    existing = {prompts(block) for block in original + previous + normalized + expanded}
    anchors = sorted({sequence[0] for sequence in existing
                      if DIRECT.fullmatch(sequence[0]) and sequence[0] not in held_out})
    drills = new_drills(random, anchors, existing, held_out, 5000)
    parts = {"older replay": older_replay, "expanded replay": expanded_replay, "new carry-forward": drills}
    mixed = [block for blocks in parts.values() for block in blocks]
    random.shuffle(mixed)
    (DATA / "arithmetic_replay_dialogues.txt").write_bytes(("\n\n".join(mixed) + "\n").encode("ascii"))
    totals = Counter({kind: sum(len(prompts(block)) for block in blocks) for kind, blocks in parts.items()})
    print(f"Wrote {len(mixed):,} dialogues with {totals.total():,} assistant replies.")
    for kind, blocks in parts.items():
        print(f"  {kind}: {len(blocks):,} dialogues, {totals[kind]:,} replies")

    memory_prefixes = ("My favorite color", "My name is ", "Call me ", "I chose ",
                       "I picked ", "I like the color ", "My fruit is ", "I'm ")
    targeted_old = [block for block in old_memory if prompts(block)[0].startswith(memory_prefixes)]
    anchored = (
        recall * 2 + [block for block in normalized if eligible(block)] + targeted_old * 8
        + random.sample(direct, 1400) + random.sample(chained, 1600) + drills
    )
    random.shuffle(anchored)
    (DATA / "arithmetic_retention_dialogues.txt").write_bytes(("\n\n".join(anchored) + "\n").encode("ascii"))
    print(f"Wrote {len(anchored):,} retention-weighted entries (including repeated recall examples).")


if __name__ == "__main__":
    main()

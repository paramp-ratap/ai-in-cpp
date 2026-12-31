"""Generate new arithmetic and follow-up dialogues for the local chat model."""

from base64 import b64decode
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product
import json
from operator import add, floordiv, mul, sub
from pathlib import Path
from random import Random
import re


DATA = Path(__file__).resolve().parent.parent / "data"
OPS = {"+": add, "-": sub, "*": mul, "/": floordiv}
WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
COLORS = ("red", "blue", "green", "yellow", "purple", "orange", "white", "black", "pink", "gray")
FRUITS = ("apple", "banana", "pear", "orange", "plum", "peach", "grape", "mango", "lime", "cherry")
OBJECTS = ("bag", "cup", "hat", "coat", "box", "bike", "mug", "book", "pen", "ball")
NAMES = ("Alex", "Sam", "Maya", "Leo", "Jamie", "Pat", "Nina", "Max", "Rose", "Kai")
CONTEXT = 96


@dataclass(frozen=True)
class Dialogue:
    kind: str
    group: tuple
    turns: tuple

    @property
    def messages(self):
        return tuple(prompt for prompt, _ in self.turns)

    def text(self):
        return "\n".join(f"User: {prompt}\nAssistant: {reply}" for prompt, reply in self.turns)


def digits(number):
    return " ".join(f"{number:02}")


def arithmetic_turn(op, left, right):
    prompt = f"Math {op} {digits(left)} {digits(right)}"
    return prompt, f"{OPS[op](left, right)}."


def direct_pools(random):
    operands = list(product(range(100), repeat=2))
    specifications = (
        ("addition", "+", 2270, lambda left, right: left + right <= 150),
        ("nonnegative subtraction", "-", 2000, lambda left, right: left >= right),
        ("negative subtraction", "-", 600, lambda left, right: left < right),
        ("multiplication", "*", 850, lambda left, right: max(left, right) < 40 and min(left, right) < 20),
        ("exact division", "/", 280, lambda left, right: left > 0 and right > 0 and left % right == 0),
    )
    for kind, op, count, accepts in specifications:
        pool = [(left, right) for left, right in operands if accepts(left, right)]
        random.shuffle(pool)
        entries = [
            Dialogue(kind, (op, left, right), (arithmetic_turn(op, left, right),))
            for left, right in pool
        ]
        yield kind, count, 24, iter(entries)


def chain_pool(random, count, kind):
    for _ in range(200_000):
        op = random.choice(("+", "+", "-", "*", "/"))
        left, right = random.randrange(40), random.randrange(20)
        if op == "*":
            left, right = left % 13, right % 13
        if op == "/":
            right = right % 9 + 1
            left = right * (left % 11)
        initial = OPS[op](left, right)
        result, previous = initial, initial
        turns = [arithmetic_turn(op, left, right)]
        for _ in range(count):
            step, amount = random.choice(("+", "-")), random.randint(1, 25)
            previous, result = result, OPS[step](result, amount)
            turns.append((f"Math next {step} {digits(amount)}", f"{result}."))
        if kind == "arithmetic with recall":
            question, answer = random.choice((
                ("What was the starting result?", initial),
                ("What was the result before the last step?", previous),
                ("What is the result now?", result),
                ("Undo the last step.", previous),
            ))
            turns.append((question, f"{answer}."))
        yield Dialogue(kind, (op, left, right), tuple(turns))


def recall_pool(random, kind):
    for _ in range(100_000):
        item, other = random.sample(OBJECTS, 2)
        first, second = random.sample(COLORS, 2)
        priority = random.randrange(2)
        if kind == "correction recall":
            correction = random.choice((
                f"It's {second} now.",
                f"Change to {second}.",
                f"I meant {second}.",
            ))
            turns = [
                (f"My {item} is {first}.", "Got it."),
                (correction, "Got it."),
                ("Color now?", f"{second.capitalize()}."),
                ("Original color?", f"{first.capitalize()}."),
            ]
            group = (kind, item, first, second)
        elif kind == "paired facts":
            facts = [(item, first), (other, second)]
            turns = [(f"My {label} is {color}.", "Got it.") for label, color in facts]
            for label, color in facts[priority:] + facts[:priority]:
                turns.append((f"{label.capitalize()} color?", f"{color.capitalize()}."))
            group = (kind, *sorted(facts))
        elif kind == "order recall":
            fruit, next_fruit = random.sample(FRUITS, 2)
            order = [("first", fruit), ("second", next_fruit)]
            group = (kind, fruit, next_fruit)
            # Vary the opening and questions while keeping each fruit pair together at split time.
            opener = random.choice((
                (f"{fruit.capitalize()} first.", f"{next_fruit.capitalize()} next."),
                (f"First: {fruit}.", f"Second: {next_fruit}."),
                (f"I picked {fruit} first.", f"Then {next_fruit}."),
            ))
            turns = [(prompt, "Got it.") for prompt in opener]
            phrases = random.choice((
                ("Pick {position}?", "{choice}."),
                ("Which came {position}?", "{choice}."),
                ("Which fruit was {position}?", "{choice}."),
            ))
            turns.extend(
                (phrases[0].format(position=position), phrases[1].format(choice=choice, position=position).capitalize())
                for position, choice in order[priority:] + order[:priority]
            )
        else:
            name, fruit = random.choice(NAMES), random.choice(FRUITS)
            turns = [
                (f"I'm {name}. Bag: {first}.", "Got it."),
                (f"Fruit: {fruit}.", "Got it."),
            ]
            queries = (
                ("My name?", f"Your name is {name}."),
                ("Bag color?", f"{first.capitalize()}."),
                ("Which fruit?", f"{fruit.capitalize()}."),
            )
            turns.extend(random.sample(queries, 2))
            group = (kind, name, fruit, first)
        yield Dialogue(kind, group, tuple(turns))


def existing_sequences():
    result = set()
    for name in ("synthetic_dialogues.txt", "math_followup_dialogues.txt",
                 "math_followup_focus.txt", "math_normalized_dialogues.txt"):
        for block in (DATA / name).read_text(encoding="ascii").strip().split("\n\n"):
            prompts = tuple(line[6:] for line in block.splitlines() if line.startswith("User: "))
            result.update(prompts[:i] for i in range(1, len(prompts) + 1))
    previous_cases = json.loads((DATA / "math_followup_eval.json").read_text(encoding="ascii"))
    result.update(tuple(case["messages"]) for case in previous_cases)
    result.update((line.split("\t", 1)[0],) for line in
                  (DATA / "synthetic_holdout.tsv").read_text(encoding="ascii").splitlines())
    return result


def context_filter():
    pattern = re.compile(rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
    ranks = {}
    for line in (DATA / "synthetic_chat.tiktoken").read_bytes().splitlines():
        token, rank = line.split()
        ranks[b64decode(token)] = int(rank)

    @cache
    def piece_size(piece):
        if piece in ranks:
            return 1
        parts = [bytes([byte]) for byte in piece]
        while len(parts) > 1:
            choices = ((ranks[left + right], index)
                       for index, (left, right) in enumerate(zip(parts, parts[1:])) if left + right in ranks)
            candidate = min(choices, default=None)
            if candidate is None:
                break
            _, index = candidate
            parts[index:index + 2] = [parts[index] + parts[index + 1]]
        return len(parts)

    def size(text):
        return sum(piece_size(piece) for piece in pattern.findall(text.encode("ascii")))

    def fits(entry):
        transcript = ""
        for question, reply in entry.turns:
            transcript += f"\nUser: {question}\nAssistant:"
            reply = " " + reply
            if size(transcript) + size(reply) > CONTEXT:
                return False
            transcript += reply
        return True

    return fits


def split_pool(pools, existing):
    train, held_out = [], []
    train_groups, held_out_groups, seen = set(), set(), set()
    fits = context_filter()
    # Allocate evaluation examples from every family before choosing any training groups.
    selected = []
    for kind, count, evaluation_count, candidates in pools:
        taken = 0
        for entry in candidates:
            key = entry.messages
            if key in existing or key in seen or (key[0].startswith("Math ") and key[:1] in existing):
                continue
            if entry.group in held_out_groups or not fits(entry):
                continue
            held_out_groups.add(entry.group)
            held_out.append(entry)
            seen.add(key)
            taken += 1
            if taken == evaluation_count:
                break
        if taken != evaluation_count:
            raise ValueError(f"Not enough evaluation conversations for {kind}")
        selected.append((kind, count, candidates))
    for kind, count, candidates in selected:
        taken = 0
        for entry in candidates:
            key = entry.messages
            if key in existing or key in seen or entry.group in held_out_groups or not fits(entry):
                continue
            train.append(entry)
            seen.add(key)
            train_groups.add(entry.group)
            taken += 1
            if taken == count:
                break
        if taken != count:
            raise ValueError(f"Not enough training conversations for {kind}: {taken} of {count}")
    assert train_groups.isdisjoint(held_out_groups)
    return train, held_out


def evaluation_case(entry):
    messages, expected = [], []
    for prompt, reply in entry.turns:
        direct = re.fullmatch(r"Math ([+*/-]) (\d) (\d) (\d) (\d)", prompt)
        relative = re.fullmatch(r"Math next ([+-]) (\d) (\d)", prompt)
        if direct:
            op, a, b, c, d = direct.groups()
            prompt = f"Compute {int(a + b)} {WORDS[op]} {int(c + d)}"
        if relative:
            op, a, b = relative.groups()
            prompt = f"Now {'add' if op == '+' else 'subtract'} {int(a + b)}."
        messages.append(prompt)
        numeric = re.fullmatch(r"(-?\d+)\.", reply)
        expected.append(numeric[1] if numeric else None if reply == "Got it." else reply)
    return {"kind": entry.kind, "messages": messages, "expected": expected}


def main():
    random = Random(2389)
    pools = list(direct_pools(random))
    for kind, steps, size in (("two-turn arithmetic", 1, 3000), ("three-turn arithmetic", 2, 3000),
                              ("arithmetic with recall", 2, 2000)):
        pools.append((kind, size, 60, chain_pool(random, steps, kind)))
    for kind, size, test_size in (("correction recall", 1500, 50), ("paired facts", 1500, 50),
                                  ("order recall", 1200, 20), ("mixed recall", 1800, 60)):
        pools.append((kind, size, test_size, recall_pool(random, kind)))
    train, held_out = split_pool(pools, existing_sequences())
    random.shuffle(train)
    (DATA / "expanded_dialogues.txt").write_bytes(("\n\n".join(item.text() for item in train) + "\n").encode("ascii"))
    cases = [evaluation_case(item) for item in held_out]
    (DATA / "expanded_dialogues_eval.json").write_text(
        json.dumps(cases, indent=2) + "\n", encoding="ascii", newline="\n"
    )
    counts = Counter(entry.kind for entry in train)
    print(f"Wrote {len(train):,} training dialogues, {sum(len(item.turns) for item in train):,} assistant replies,")
    print(f"and {len(held_out):,} held-out conversations.")
    for kind, count in counts.items():
        print(f"  {kind}: {count:,}")


if __name__ == "__main__":
    main()

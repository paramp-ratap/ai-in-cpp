"""Build a deterministic 10,000-conversation corpus and a separate evaluation set."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random

from make_arithmetic_replay import held_out_starts, prompts, read_blocks
from make_expanded_dialogues import Dialogue, context_filter
from make_topic_dialogues import EVERYDAY, MATH_CONCEPTS, SCIENCE, serialize, test_case


DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ("Ali", "Ana", "Ben", "Dev", "Emma", "Ira", "Kai", "Leo", "Max", "Mia", "Noah", "Ria", "Sam", "Uma", "Zoe")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
COLORS = ("red", "blue", "green", "yellow", "orange", "purple", "black", "white", "gray", "pink")


def memory():
    kind = "memory"
    for item, first, change in product(
        ("bottle", "lamp", "folder", "bag", "cup", "hat", "pen", "scarf", "box", "chair"), COLORS, COLORS
    ):
        if first == change:
            continue
        for start, correction in (
            (f"My {item} is {first}.", f"It's {change} now."),
            (f"The {item} is {first}.", f"Change it to {change}."),
            (f"I chose a {first} {item}.", f"I meant {change}."),
        ):
            base = ((start, "Got it."), (correction, "Got it."))
            for question, answer in (("Which color now?", change), ("What was the first color?", first)):
                yield Dialogue(kind, (item, first, change), base + ((question, answer.capitalize() + "."),))

    for name, hobby, day in product(
        NAMES, ("reading", "drawing", "running", "chess", "baking", "cycling", "swimming", "singing"), DAYS
    ):
        base = ((f"I'm {name}. I enjoy {hobby}.", "Nice to meet you."),
                (f"I plan to go on {day}.", "Got it."))
        for question, answer in (("What do I enjoy?", f"You enjoy {hobby}."),
                                 ("What day did I pick?", f"You picked {day}."),
                                 ("What should you call me?", f"I should call you {name}.")):
            yield Dialogue(kind, (name, hobby, day), base + ((question, answer),))


def planning():
    kind = "planning"
    for (goal, advice, action), minutes in product(EVERYDAY, range(2, 21)):
        for frame in ("I have {} minutes to {}. Any tips?", "Help me use {} minutes to {}.",
                      "Can I {} in {} minutes?", "I want to {} and have {} minutes."):
            head = frame.format(goal, minutes) if frame.startswith(("Can", "I want")) else frame.format(minutes, goal)
            first = (head, advice)
            yield Dialogue(kind, (goal, minutes), (first,))
            for follow_up in ("Where should I start?", "Give me one small step.", "What can I try first?"):
                yield Dialogue(kind, (goal, minutes), (first, (follow_up, action)))
            yield Dialogue(kind, (goal, minutes), (first, ("How long should I begin with?",
                                                            f"Try {min(5, minutes)} minutes first.")))


def social():
    kind = "social"
    reasons = ("helping me study", "lending me a book", "watering my plants", "taking notes",
               "helping me move", "sharing your lunch", "waiting for me", "showing me the way",
               "bringing a snack", "checking my work", "finding my keys", "writing back")
    events = ("a picnic", "a study session", "a game night", "a walk", "a book club meeting",
              "a movie night", "a drawing session", "a short practice")
    for name, reason in product(NAMES, reasons):
        for request in (f"Help me thank {name} for {reason}.", f"Write a note to {name} for {reason}.",
                        f"I want to thank {name} for {reason}. What can I say?"):
            first = (request, f"Thanks for {reason}, {name}. I appreciate it.")
            yield Dialogue(kind, (name, reason), (first,))
            for follow_up in ("Make it shorter.", "Can you say it in one sentence?"):
                yield Dialogue(kind, (name, reason), (first, (follow_up, f"Thanks for {reason}, {name}.")))
    for name, event, day in product(NAMES, events, DAYS):
        first = (f"Ask {name} to join {event} on {day}.", f"Hi {name}, want to join {event} on {day}?")
        yield Dialogue(kind, (name, event, day), (first,))
        yield Dialogue(kind, (name, event, day), (first, ("Which day is it on?", f"It is on {day}.")))


def study():
    kind = "study"
    styles = ("Could we review {}?", "I'm studying {}. Help?", "Remind me what {} means.",
              "I need to explain {}.", "What should I know about {}?", "Quick review of {}?",
              "Teach me about {}.", "How would you explain {}?")
    for (topic, definition, example), frame in product(SCIENCE + MATH_CONCEPTS, styles):
        first = (frame.format(topic), definition)
        group = (topic, frame)
        yield Dialogue(kind, group, (first,))
        for follow_up in ("Give a real example.", "Can you show an example?", "Name one example.",
                          "What is a simple example?", "How does that look in real life?"):
            yield Dialogue(kind, group, (first, (follow_up, example)))


def numbers():
    kind = "numbers"
    for a, b, objects in product(range(2, 12), range(2, 10), ("pens", "stickers", "oranges", "apples")):
        first = (f"I packed {a} {objects}. I added {b} more. How many now?", f"{a + b}.")
        second = (f"I took out {b}. How many now?", f"{a}.")
        yield Dialogue(kind, ("add", a, b, objects), (first,))
        yield Dialogue(kind, ("add", a, b, objects), (first, second))
        first = (f"Each of {a} bags holds {b} {objects}. How many are there?", f"{a * b}.")
        yield Dialogue(kind, ("multiply", a, b, objects), (first,))
        yield Dialogue(kind, ("multiply", a, b, objects), (first, (f"Remove one bag. How many now?", f"{(a - 1) * b}.")))
        first = (f"Split {a * b} {objects} among {a} people. How many each?", f"{b}.")
        yield Dialogue(kind, ("divide", a, b, objects), (first,))


def earlier_sequences():
    files = ("synthetic_dialogues.txt", "math_followup_dialogues.txt", "math_followup_focus.txt",
             "math_normalized_dialogues.txt", "expanded_dialogues.txt", "arithmetic_replay_dialogues.txt",
             "arithmetic_retention_dialogues.txt", "topic_replay_dialogues.txt", "topic_review_dialogues.txt")
    return {prompts(block) for filename in files for block in read_blocks(filename)}


def existing_evaluation_starts():
    starts = held_out_starts()
    for filename in ("math_followup_eval.json", "topic_dialogues_eval.json"):
        cases = json.loads((DATA / filename).read_text(encoding="ascii"))
        starts.update(case["messages"][0] for case in cases)
    starts.update(line.split("\t", 1)[0] for line in
                  (DATA / "synthetic_holdout.tsv").read_text(encoding="ascii").splitlines())
    return starts


def main():
    rng = Random(3491)
    fits = context_filter()
    excluded = existing_evaluation_starts()
    seen = earlier_sequences()
    train, evaluation = [], []
    for pool, count in ((memory(), 3300), (planning(), 2200), (social(), 1800), (study(), 1500), (numbers(), 1200)):
        candidates = list(pool)
        rng.shuffle(candidates)
        family, used, held_groups = [], set(), set()
        for entry in candidates:
            if entry.messages in seen or entry.messages[0] in excluded or entry.group in held_groups or not fits(entry):
                continue
            evaluation.append(entry)
            used.add(entry.messages)
            excluded.add(entry.messages[0])
            held_groups.add(entry.group)
            if len(held_groups) == 12:
                break
        assert len(held_groups) == 12
        for entry in candidates:
            if (entry.messages in seen or entry.messages in used or entry.messages[0] in excluded
                    or entry.group in held_groups or not fits(entry)):
                continue
            used.add(entry.messages)
            family.append(entry)
            if len(family) == count:
                break
        if len(family) != count:
            raise ValueError(f"Found {len(family)} conversations, needed {count}")
        train.extend(family)
        seen.update(used)
    assert len(train) == 10000 and len(evaluation) == 60
    assert all(entry.messages[0] not in excluded for entry in train)
    rng.shuffle(train)
    (DATA / "conversations_10k.txt").write_bytes(
        ("\n\n".join(serialize(entry.turns) for entry in train) + "\n").encode("ascii")
    )
    (DATA / "conversations_10k_eval.json").write_text(
        json.dumps([test_case(entry.kind, entry.turns) for entry in evaluation], indent=2) + "\n",
        encoding="ascii", newline="\n"
    )
    print(f"{len(train):,} conversations and {sum(len(entry.turns) for entry in train):,} assistant replies")
    print(dict(Counter(entry.kind for entry in train)))
    print(f"{len(evaluation)} held-out conversations")


if __name__ == "__main__":
    main()

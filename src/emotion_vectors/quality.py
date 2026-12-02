"""Check an emotion-story dataset before extracting vectors from it.

    uv run python -m emotion_vectors.quality                       # data/stories
    uv run python -m emotion_vectors.quality path/to/stories --json report.json
    uv run python -m emotion_vectors.quality path/to/stories --tokenizer google/gemma-4-E4B-it

Input: a directory of JSONL files, one row per story: {"emotion", "topic", "text"} (`k`,
the story's number within its reply, is optional; other keys are ignored). A file named
neutral.jsonl is the neutral set (rows need no "emotion"). That is the format
`python -m emotion_vectors.stories build` writes, but any dataset in it can be checked.

Each check is a pure function from stories to a `Report` (summary lines, JSON-able stats,
and issues at three levels):
  error    breaks a rule of the paper or loses data (emotion word used, exact duplicate,
           story dropped by extraction, malformed row)
  warning  worth a look (missing topics, several paragraphs, near-duplicates, overused
           names or openings)
  note     may well be fine (another emotion's word in a story)

The CLI prints a summary per check and exits 0, or 1 with --strict if there are errors.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .emotions import EMOTION_FORMS
from .paths import DATA

NEUTRAL = "neutral"
START_TOKEN = 50  # extract.story_means averages from this token on
MAX_TOKENS = 512  # and truncates stories to this many


@dataclass
class Story:
    emotion: str  # "neutral" for the neutral set
    topic: int | str | None
    text: str
    k: int | None = None
    source: str = ""  # file name and line, for messages
    line: int = 0

    @property
    def id(self) -> str:
        t = f"{self.topic:03d}" if isinstance(self.topic, int) else str(self.topic)
        return f"{self.emotion}/{t}#{self.k if self.k is not None else f'L{self.line}'}"

    @property
    def neutral(self) -> bool:
        return self.emotion == NEUTRAL


@dataclass
class Issue:
    level: str  # "error" | "warning" | "note"
    where: str
    message: str


@dataclass
class Report:
    check: str
    summary: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: str, where: str, message: str) -> None:
        self.issues.append(Issue(level, where, message))

    def count(self, level: str) -> int:
        return sum(i.level == level for i in self.issues)


# --- loading ----------------------------------------------------------------------------

def load_dir(directory: Path) -> tuple[list[Story], Report]:
    """Every story in directory/*.jsonl, plus a report of rows that couldn't be read."""
    rep = Report("load")
    stories: list[Story] = []
    files = sorted(Path(directory).glob("*.jsonl"))
    if not files:
        rep.add("error", str(directory), "no .jsonl files")
    for p in files:
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if not line.strip():
                continue
            where = f"{p.name}:{n}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                rep.add("error", where, f"not JSON ({e.msg})")
                continue
            emotion = NEUTRAL if p.stem == NEUTRAL else row.get("emotion")
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                rep.add("error", where, "no text")
                continue
            if not emotion:
                rep.add("error", where, "no emotion")
                continue
            if emotion != NEUTRAL and emotion != p.stem:
                rep.add("warning", where, f"emotion '{emotion}' in {p.name}")
            stories.append(Story(emotion, row.get("topic"), text.strip(), row.get("k"), p.name, n))
    rep.summary.append(f"{len(stories)} stories from {len(files)} files")
    rep.stats = {"files": len(files), "stories": len(stories)}
    return stories, rep


# --- word forms ---------------------------------------------------------------------------

def inflections(word: str) -> list[str]:
    """The word plus simple English inflections, for emotions not in EMOTION_FORMS. Crude
    on purpose (it can't know "anger" from "angry"); pass --forms to be exact."""
    w = word.lower()
    out = {w, w + "s", w + "ly", w + "ness", w + "ed", w + "ing", w + "er", w + "est"}
    if w.endswith("y"):
        out |= {w[:-1] + s for s in ("ily", "iness", "ier", "iest", "ied", "ies")}
    if w.endswith("e"):
        out |= {w + "d", w + "r", w + "st", w[:-1] + "ing"}
    if w.endswith("ed"):
        out |= {w[:-1], w[:-1] + "s", w[:-2] + "ing"}  # frustrated -> frustrate, frustrating
    return sorted(out)


def emotion_forms(emotions, extra: dict[str, list[str]] | None = None) -> dict[str, list[str]]:
    """Forms that count as naming each emotion: `extra` (from --forms) if it lists the
    emotion, else EMOTION_FORMS, else `inflections`."""
    extra = extra or {}
    out = {}
    for e in emotions:
        if e == NEUTRAL:
            continue
        out[e] = [f.lower() for f in extra[e]] if e in extra else EMOTION_FORMS.get(e) or inflections(e)
    return out


def find_forms(text: str, forms: list[str]) -> list[str]:
    """Forms used in `text`, as whole words, ignoring case (as stories.check_story does)."""
    if not forms:
        return []
    pat = re.compile(rf"\b({'|'.join(map(re.escape, forms))})\b", re.IGNORECASE)
    return [m.group(0) for m in pat.finditer(text)]


# --- text helpers ---------------------------------------------------------------------------

def words(text: str) -> list[str]:
    return text.split()


def paragraphs(text: str) -> int:
    """Non-blank lines: generated stories don't hard-wrap, so each one is a paragraph."""
    return sum(1 for line in text.splitlines() if line.strip())


def topic_key(topic) -> tuple:
    """Sort key: numeric topics in numeric order, then any others as text."""
    return (0, topic, "") if isinstance(topic, int) else (1, 0, str(topic))


def by_emotion(stories: list[Story]) -> dict[str, list[Story]]:
    out: dict[str, list[Story]] = defaultdict(list)
    for s in stories:
        out[s.emotion].append(s)
    return dict(sorted(out.items()))


def five_numbers(xs) -> dict:
    xs = sorted(xs)
    if not xs:
        return {}
    return {"min": xs[0], "median": statistics.median(xs), "mean": round(statistics.fmean(xs), 1),
            "max": xs[-1]}


# --- checks -----------------------------------------------------------------------------------

def check_counts(stories: list[Story]) -> Report:
    """Stories per emotion and per (emotion, topic). Warns about topics an emotion lacks
    (relative to the topics any emotion has) and groups whose size differs from the usual."""
    rep = Report("counts")
    groups = by_emotion(stories)
    emo = {e: g for e, g in groups.items() if e != NEUTRAL}
    per_topic = {e: Counter(s.topic for s in g) for e, g in emo.items()}
    all_topics = sorted({t for c in per_topic.values() for t in c}, key=topic_key)
    sizes = Counter(n for c in per_topic.values() for n in c.values())
    usual = sizes.most_common(1)[0][0] if sizes else 0
    rep.stats = {
        "emotions": {e: len(g) for e, g in emo.items()},
        "neutral": len(groups.get(NEUTRAL, [])),
        "topics": len(all_topics),
        "stories_per_topic": {str(n): c for n, c in sorted(sizes.items())},
        "missing_topics": {},
    }
    for e, c in per_topic.items():
        missing = [t for t in all_topics if t not in c]
        if missing:
            rep.stats["missing_topics"][e] = missing
            rep.add("warning", e, f"no stories for {len(missing)} of {len(all_topics)} topics "
                                  f"({_short_list(missing)})")
        for t, n in sorted(c.items(), key=lambda x: topic_key(x[0])):
            if n != usual:
                rep.add("warning", f"{e}/{t}", f"{n} stories (most groups have {usual})")
    if emo:
        lo, hi = min(emo.items(), key=lambda x: len(x[1])), max(emo.items(), key=lambda x: len(x[1]))
        rep.summary.append(f"{len(emo)} emotions, {sum(len(g) for g in emo.values())} stories, "
                           f"{len(all_topics)} topics; {rep.stats['neutral']} neutral")
        rep.summary.append(f"per emotion: {len(lo[1])} ({lo[0]}) to {len(hi[1])} ({hi[0]}); "
                           f"per (emotion, topic) usually {usual}")
    else:
        rep.add("error", "dataset", "no emotion stories")
    return rep


def check_length(stories: list[Story], count_tokens: Callable[[str], int] | None = None,
                 min_words: int = 60, fence: float = 3.0) -> Report:
    """Words and paragraphs per story. Warns about stories of more than one paragraph (the
    paper asks for roughly one), under `min_words`, or outside the IQR fence (`fence` x IQR
    beyond the quartiles) of their emotion. With `count_tokens`, errors for stories of
    <= 50 tokens (extraction drops them) and reports tokens left after the first 50."""
    rep = Report("length")
    for e, g in by_emotion(stories).items():
        n_words = [len(words(s.text)) for s in g]
        q1, q3 = np.percentile(n_words, [25, 75])
        lo, hi = q1 - fence * (q3 - q1), q3 + fence * (q3 - q1)
        n_para = [paragraphs(s.text) for s in g]
        st = {"words": five_numbers(n_words), "paragraphs": dict(sorted(Counter(n_para).items()))}
        for s, w, p in zip(g, n_words, n_para):
            if not s.neutral and p > 1:
                rep.add("warning", s.id, f"{p} paragraphs")
            if not s.neutral and w < min_words:
                rep.add("warning", s.id, f"{w} words (under {min_words})")
            elif w < lo or w > hi:
                rep.add("warning", s.id, f"{w} words, unusual for {e} ({q1:.0f}-{q3:.0f} typical)")
        if count_tokens is not None:
            toks = [count_tokens(s.text) for s in g]
            left = [min(t, MAX_TOKENS) - START_TOKEN for t in toks if t > START_TOKEN]
            st["tokens"] = five_numbers(toks)
            st["tokens_after_50"] = five_numbers(left)
            st["dropped"] = sum(t <= START_TOKEN for t in toks)
            st["truncated"] = sum(t > MAX_TOKENS for t in toks)
            for s, t in zip(g, toks):
                if t <= START_TOKEN:
                    rep.add("error", s.id, f"{t} tokens: extraction skips stories of <= {START_TOKEN}")
        rep.stats[e] = st
    allw = [len(words(s.text)) for s in stories if not s.neutral]
    multi = sum(paragraphs(s.text) > 1 for s in stories if not s.neutral)
    if allw:
        rep.summary.append(f"words per story: median {statistics.median(allw):.0f} "
                           f"(range {min(allw)}-{max(allw)}); {multi} stories with more than one paragraph")
    if count_tokens is not None:
        emo = {e: st for e, st in rep.stats.items() if e != NEUTRAL}
        left = [st["tokens_after_50"]["median"] for st in emo.values() if st["tokens_after_50"]]
        dropped = sum(st["dropped"] for st in emo.values())
        trunc = sum(st["truncated"] for st in emo.values())
        rep.summary.append(f"tokens after the first {START_TOKEN}: median per emotion "
                           f"{min(left, default=0):.0f}-{max(left, default=0):.0f}; "
                           f"{dropped} dropped (<= {START_TOKEN} tokens), {trunc} truncated at {MAX_TOKENS}")
        if NEUTRAL in rep.stats:
            st = rep.stats[NEUTRAL]
            rep.summary.append(f"neutral: median {st['tokens']['median']:.0f} tokens; "
                               f"{st['dropped']} dropped, {st['truncated']} truncated at {MAX_TOKENS}")
    return rep


def check_emotion_words(stories: list[Story], forms: dict[str, list[str]]) -> Report:
    """Errors for stories that name their own emotion (the paper: the emotion is conveyed
    indirectly, never with the emotion word). Whole words, any case."""
    rep = Report("emotion words")
    per: Counter = Counter()
    for s in stories:
        if s.neutral:
            continue
        hits = find_forms(s.text, forms.get(s.emotion, []))
        if hits:
            per[s.emotion] += 1
            rep.add("error", s.id, f"uses {', '.join(repr(h) for h in dict.fromkeys(hits))} "
                                   f"(a form of '{s.emotion}')")
    rep.stats = {"stories_using_own_word": dict(per),
                 "forms": {e: f for e, f in forms.items() if e not in EMOTION_FORMS or f != EMOTION_FORMS[e]}}
    n = sum(per.values())
    rep.summary.append(f"{n} stories name their own emotion" + (f" ({_top(per)})" if n else ""))
    fallback = [e for e in forms if e not in EMOTION_FORMS]
    if fallback:
        rep.summary.append(f"forms for {', '.join(fallback)}: from --forms or simple inflections")
    return rep


def shingles(text: str, n: int = 3) -> set[str]:
    """Overlapping n-word sequences, lowercased, punctuation dropped."""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


def incidence(sets: list[set[str]]):
    """Sparse 0/1 matrix [len(sets), distinct items]: row i marks the items of sets[i]."""
    from scipy.sparse import csr_matrix

    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, s in enumerate(sets):
        for x in s:
            rows.append(i)
            cols.append(vocab.setdefault(x, len(vocab)))
    return csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                      shape=(len(sets), max(1, len(vocab))))


def jaccard_matrix(sets: list[set[str]]) -> np.ndarray:
    """Pairwise Jaccard similarity of the given sets ([n, n], dense: small inputs only)."""
    m = incidence(sets)
    inter = (m @ m.T).toarray()
    size = np.asarray(m.sum(1)).ravel()
    union = size[:, None] + size[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


MAX_CELLS = 2_000_000  # rows per chunk x group size: bounds similar_pairs' memory


def similar_pairs(sets: list[set[str]], keys: list, threshold: float,
                  max_cells: int = MAX_CELLS) -> tuple[list[tuple[int, int, float]], float]:
    """Pairs (i < j) with Jaccard similarity >= threshold, and the highest similarity of any
    pair. Pairs with equal `keys` (the same text) are skipped. Works on a few rows at a time
    against the sparse matrix, touching only pairs that share an item, so memory stays
    around `max_cells` entries however large the group."""
    m = incidence(sets)
    size = np.asarray(m.sum(1)).ravel()
    key_ids = np.unique(np.array([str(k) for k in keys]), return_inverse=True)[1]
    step = max(1, max_cells // max(1, len(sets)))
    out, best = [], 0.0
    for r0 in range(0, len(sets), step):
        inter = (m[r0 : r0 + step] @ m.T).tocoo()
        i, j, x = inter.row + r0, inter.col, inter.data
        keep = (j > i) & (key_ids[i] != key_ids[j])
        i, j, x = i[keep], j[keep], x[keep]
        sim = x / (size[i] + size[j] - x)
        if len(sim):
            best = max(best, float(sim.max()))
        hit = sim >= threshold
        out += [(int(a), int(b), float(c)) for a, b, c in zip(i[hit], j[hit], sim[hit])]
    return out, best


def check_near_duplicates(stories: list[Story], threshold: float = 0.4, n: int = 3) -> Report:
    """Exact duplicates anywhere (error), and pairs whose word n-gram Jaccard similarity is
    at least `threshold` (warning): among all stories of a topic (any emotion), and among
    all stories of an emotion (any topic). Neutral dialogues are left out of the similarity
    part."""
    rep = Report("near-duplicates")
    seen: dict[str, Story] = {}
    exact = 0
    for s in stories:
        key = _norm(s.text)
        if key in seen:
            exact += 1
            rep.add("error", s.id, f"same text as {seen[key].id}")
        else:
            seen[key] = s
    idx = [k for k, s in enumerate(stories) if not s.neutral]
    groups: dict = defaultdict(list)
    for k in idx:
        groups[("topic", topic_key(stories[k].topic))].append(k)
        groups[("emotion", stories[k].emotion)].append(k)
    sh = {k: shingles(stories[k].text, n) for k in idx}
    found: dict[tuple[int, int], float] = {}  # by row position: ids can repeat
    best = 0.0
    for _g, members in sorted(groups.items()):
        pairs, top = similar_pairs([sh[k] for k in members], [_norm(stories[k].text) for k in members],
                                   threshold)
        best = max(best, top)
        for a, b, x in pairs:
            found[(members[a], members[b])] = x
    kinds = Counter()
    for (a, b), x in sorted(found.items(), key=lambda p: -p[1]):
        sa, sb = stories[a], stories[b]
        kind = ("same emotion and topic" if sa.emotion == sb.emotion and sa.topic == sb.topic
                else "same emotion, other topic" if sa.emotion == sb.emotion
                else "different emotions")
        kinds[kind] += 1
        rep.add("warning", f"{sa.id} ~ {sb.id}", f"similarity {x:.2f} ({kind})")
    rep.issues.sort(key=lambda i: (i.level != "error", -_sim_of(i)))
    rep.stats = {"exact": exact, "within_group": kinds["same emotion and topic"],
                 "same_emotion_other_topic": kinds["same emotion, other topic"],
                 "across_emotions": kinds["different emotions"],
                 "threshold": threshold, "shingle": n, "max_similarity": round(best, 3)}
    rep.summary.append(f"{exact} exact duplicates; pairs at Jaccard >= {threshold} on {n}-word "
                       f"shingles: {kinds['same emotion and topic']} same (emotion, topic), "
                       f"{kinds['same emotion, other topic']} same emotion across topics, "
                       f"{kinds['different emotions']} across emotions (same topic); highest {best:.2f}")
    return rep


def first_words(text: str, n: int) -> str:
    return " ".join(re.findall(r"[A-Za-z0-9']+", text)[:n])


# Capitalised words that start many sentences or aren't names.
NOT_NAMES = {"I", "I'm", "I'd", "I'll", "I've", "The", "A", "An", "And", "But", "Or", "So", "Then", "When", "While", "After", "Before", "As", "If", "It", "It's", "Its", "He", "She", "They", "We", "You", "His", "Her", "Their", "Our", "My", "Your", "This", "That", "These", "Those", "There", "Here", "What", "Why", "How", "Who", "Where", "Which", "One", "Two", "Three", "No", "Yes", "Not", "Now", "Just", "Even", "Still", "For", "At", "In", "On", "Of", "To", "By", "With", "From", "Into", "Over", "Under", "All", "Every", "Each", "Some", "Most", "Mr", "Mrs", "Ms", "Dr", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December", "OK", "Okay", "God", "Mom", "Dad", "Mum", "Grandma", "Grandpa", "Human", "Assistant"}


def names_in(text: str) -> set[str]:
    """Capitalised words not at a sentence start, not right after an opening quote (the
    first word of speech), and not in NOT_NAMES: mostly names."""
    out = set()
    for m in re.finditer(r"\b[A-Z][a-z]+(?:'s)?\b", text):
        if m.start() and text[m.start() - 1] in "\"“‘":
            continue
        before = text[: m.start()].rstrip(" \"'“‘(")
        if not before or before[-1] in ".!?:\n":
            continue
        w = m.group(0).removesuffix("'s")
        if w not in NOT_NAMES:
            out.add(w)
    return out


def check_diversity(stories: list[Story], top: int = 10, name_share: float = 0.03,
                    opening_share: float = 0.05) -> Report:
    """Most common first words, first three words and (likely) character names, counted as
    the share of stories using them. Warns when one name appears in at least `name_share`
    of stories, or one three-word opening starts at least `opening_share` of them: a sign
    the generator keeps reusing it."""
    rep = Report("diversity")
    g = [s for s in stories if not s.neutral]
    if not g:
        return rep
    n = len(g)
    first = Counter(first_words(s.text, 1) for s in g)
    first3 = Counter(first_words(s.text, 3) for s in g)
    names = Counter(x for s in g for x in sorted(names_in(s.text)))  # sorted: stable ties
    rep.stats = {"stories": n,
                 "first_word": first.most_common(top),
                 "first_three_words": first3.most_common(top),
                 "names": names.most_common(top),
                 "distinct_names": len(names)}
    for name, c in names.most_common():
        if c / n < name_share:
            break
        rep.add("warning", name, f"in {c} stories ({c / n:.1%})")
    for phrase, c in first3.most_common():
        if c / n < opening_share:
            break
        rep.add("warning", f'"{phrase} ..."', f"opens {c} stories ({c / n:.1%})")
    pct = lambda items: ", ".join(f"{k} {c / n:.0%}" for k, c in items)
    rep.summary.append(f"first words: {pct(first.most_common(5))}")
    rep.summary.append(f"openings: {pct(first3.most_common(3))}")
    rep.summary.append(f"names ({len(names)} distinct): {pct(names.most_common(8))}")
    return rep


def check_leakage(stories: list[Story], forms: dict[str, list[str]]) -> Report:
    """Notes for stories that use another emotion's word (a calm story saying "anxious",
    or a neutral dialogue saying "happy"). Often legitimate (another character, a negation),
    so these are notes, not errors; a lot of one pair may blur the two vectors."""
    rep = Report("leakage")
    owners: dict[str, set[str]] = defaultdict(set)  # form -> emotions it names
    for e, fs in forms.items():
        for f in fs:
            owners[f.lower()].add(e)
    pairs: Counter = Counter()
    leaking = 0  # stories, counted by row: ids can repeat (duplicate k, misfiled rows)
    for s in stories:
        own = set(forms.get(s.emotion, []))
        found: dict[str, list[str]] = defaultdict(list)  # other emotion -> words used
        for h in find_forms(s.text, list(owners)):
            if h.lower() not in own:
                for other in sorted(owners[h.lower()] - {s.emotion}):
                    found[other].append(h)
        leaking += bool(found)
        for other, hits in found.items():
            pairs[(s.emotion, other)] += 1
            rep.add("note", s.id, f"uses {', '.join(repr(h) for h in dict.fromkeys(hits))} ('{other}')")
    per_story = Counter(s.emotion for s in stories)
    rep.stats = {"pairs": [{"story": a, "word_of": b, "stories": c, "share": round(c / per_story[a], 3)}
                           for (a, b), c in pairs.most_common()]}
    rep.stats["stories"] = leaking
    rep.summary.append(f"{leaking} stories use another emotion's word")
    if pairs:
        rep.summary.append("most common: " + ", ".join(
            f"{b} in {a} {c}/{per_story[a]}" for (a, b), c in pairs.most_common(5)))
    return rep


def run_checks(stories: list[Story], forms: dict[str, list[str]],
               count_tokens: Callable[[str], int] | None = None, dup_threshold: float = 0.4,
               shingle: int = 3, min_words: int = 60, top: int = 10) -> list[Report]:
    return [
        check_counts(stories),
        check_length(stories, count_tokens, min_words),
        check_emotion_words(stories, forms),
        check_near_duplicates(stories, dup_threshold, shingle),
        check_diversity(stories, top),
        check_leakage(stories, forms),
    ]


# --- output ------------------------------------------------------------------------------------

LEVELS = ("error", "warning", "note")


def format_report(rep: Report, show: int = 5) -> str:
    counts = ", ".join(f"{rep.count(l)} {l}s" for l in LEVELS if rep.count(l))
    lines = [f"== {rep.check}" + (f" ({counts})" if counts else "")]
    lines += [f"  {s}" for s in rep.summary]
    for level in LEVELS:
        items = [i for i in rep.issues if i.level == level]
        for i in items[:show]:
            lines.append(f"  {level.upper():7s} {i.where}: {i.message}")
        if len(items) > show:
            lines.append(f"  {'':7s} ... and {len(items) - show} more {level}s")
    return "\n".join(lines)


def to_json(reports: list[Report], directory: Path) -> dict:
    return {"dir": str(directory),
            "totals": {l: sum(r.count(l) for r in reports) for l in LEVELS},
            "checks": {r.check: asdict(r) for r in reports}}


def gemma_token_counter(name: str) -> Callable[[str], int]:
    """Token counts as extract.story_means sees them (tokenizer defaults, so BOS included)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    return lambda text: len(tok(text).input_ids)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _short_list(xs, n: int = 8) -> str:
    return ", ".join(map(str, xs[:n])) + (f", ... ({len(xs) - n} more)" if len(xs) > n else "")


def _top(c: Counter, n: int = 5) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.most_common(n))


def _sim_of(issue: Issue) -> float:
    m = re.match(r"similarity ([0-9.]+)", issue.message)
    return float(m.group(1)) if m else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check an emotion-story dataset (see module docstring).")
    ap.add_argument("dir", type=Path, nargs="?", default=DATA / "stories",
                    help="directory of <emotion>.jsonl files (default: data/stories)")
    ap.add_argument("--json", type=Path, help="also write the full report here")
    ap.add_argument("--strict", action="store_true", help="exit 1 if there are errors")
    ap.add_argument("--forms", type=Path, help='JSON {"emotion": ["form", ...]} replacing the built-in forms')
    ap.add_argument("--tokenizer", help="count tokens with this Hugging Face tokenizer (e.g. google/gemma-4-E4B-it)")
    ap.add_argument("--dup-threshold", type=float, default=0.4, help="Jaccard similarity to report (default 0.4)")
    ap.add_argument("--shingle", type=int, default=3, help="words per shingle (default 3)")
    ap.add_argument("--min-words", type=int, default=60, help="warn below this many words (default 60)")
    ap.add_argument("--top", type=int, default=10, help="entries in the diversity lists (default 10)")
    ap.add_argument("--show", type=int, default=5, help="issues printed per level and check (default 5)")
    args = ap.parse_args(argv)

    directory = args.dir.resolve()
    stories, load_rep = load_dir(directory)
    extra = json.loads(args.forms.read_text()) if args.forms else None
    forms = emotion_forms(sorted({s.emotion for s in stories}), extra)
    count = gemma_token_counter(args.tokenizer) if args.tokenizer else None
    reports = [load_rep] + (run_checks(stories, forms, count, args.dup_threshold, args.shingle,
                                       args.min_words, args.top) if stories else [])
    print(f"checking {directory}\n")
    print("\n\n".join(format_report(r, args.show) for r in reports))
    totals = {l: sum(r.count(l) for r in reports) for l in LEVELS}
    print(f"\n{totals['error']} errors, {totals['warning']} warnings, {totals['note']} notes")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(to_json(reports, directory), indent=1, ensure_ascii=False))
        print(f"report -> {args.json}")
    return 1 if args.strict and totals["error"] else 0


if __name__ == "__main__":
    sys.exit(main())

import json

import pytest

import emotion_vectors.quality as q
from emotion_vectors.quality import Story

FILLER = ["the", "morning", "light", "came", "through", "the", "kitchen", "window", "while", "she", "poured", "coffee", "and", "read", "the", "letter", "from", "her", "brother", "about", "the", "farm", "and", "the", "long", "winter", "ahead"]


def text(n_words: int, seed: int = 0, prefix: str = "") -> str:
    """n_words of filler, rotated by `seed` so different seeds share few shingles."""
    w = [f"{FILLER[(i * (seed + 1) + seed) % len(FILLER)]}{seed if i % 3 == 0 else ''}"
         for i in range(n_words)]
    return (prefix + " " + " ".join(w)).strip()


def story(emotion="calm", topic=0, k=0, t=None, **kw) -> Story:
    return Story(emotion, topic, t if t is not None else text(80, seed=k + 10 * topic), k, **kw)


# --- loading ------------------------------------------------------------------------------

def test_load_dir_reads_rows_neutral_and_reports_bad_ones(tmp_path):
    (tmp_path / "calm.jsonl").write_text("\n".join([
        json.dumps({"emotion": "calm", "topic": 1, "k": 0, "text": " a story ", "problems": []}),
        "",
        "{not json",
        json.dumps({"emotion": "calm", "topic": 1, "text": ""}),
        json.dumps({"topic": 1, "text": "no emotion"}),
        json.dumps({"emotion": "sad", "topic": 2, "text": "filed under calm"}),
    ]))
    (tmp_path / "neutral.jsonl").write_text(json.dumps({"topic": 0, "k": 1, "text": "Human: hi"}) + "\n")
    stories, rep = q.load_dir(tmp_path)
    assert [(s.emotion, s.topic, s.k, s.text) for s in stories] == [
        ("calm", 1, 0, "a story"), ("sad", 2, None, "filed under calm"), ("neutral", 0, 1, "Human: hi")]
    assert stories[0].id == "calm/001#0" and stories[1].id == "sad/002#L6" and stories[2].neutral
    assert [(i.level, i.where) for i in rep.issues] == [
        ("error", "calm.jsonl:3"), ("error", "calm.jsonl:4"), ("error", "calm.jsonl:5"),
        ("warning", "calm.jsonl:6")]
    assert rep.stats == {"files": 2, "stories": 3}


def test_load_dir_empty(tmp_path):
    stories, rep = q.load_dir(tmp_path)
    assert stories == [] and rep.count("error") == 1


def test_topic_key_orders_numbers_numerically():
    assert sorted([10, "b", 2, None, 1], key=q.topic_key) == [1, 2, 10, None, "b"]


def test_story_id_with_string_topic():
    assert Story("x", "beach", "t", 3).id == "x/beach#3"


# --- forms ---------------------------------------------------------------------------------

def test_inflections():
    assert {"hopeful", "hopefully", "hopefulness"} <= set(q.inflections("hopeful"))
    assert {"worry", "worried", "worrying", "worries"} <= set(q.inflections("worry"))
    assert {"frustrated", "frustrate", "frustrating"} <= set(q.inflections("Frustrated"))
    assert {"serene", "serenely"} <= set(q.inflections("serene"))


def test_emotion_forms_known_fallback_and_user():
    f = q.emotion_forms(["calm", "hopeful", "neutral", "sad"], {"sad": ["Sad", "sorrow"]})
    assert f["calm"] == q.EMOTION_FORMS["calm"]
    assert "hopefully" in f["hopeful"] and "neutral" not in f
    assert f["sad"] == ["sad", "sorrow"]  # user forms replace the built-in ones


def test_find_forms_whole_words_any_case():
    assert q.find_forms("Calm down. She was calmer; the calmest.", ["calm", "calmer"]) == ["Calm", "calmer"]
    assert q.find_forms("happened, saddle", ["happy", "sad"]) == []
    assert q.find_forms("anything", []) == []


# --- counts -------------------------------------------------------------------------------

def test_check_counts_missing_and_uneven_topics():
    stories = ([story("calm", t, k) for t in (0, 1) for k in range(3)]
               + [story("sad", 0, k) for k in range(3)] + [story("sad", 1, k) for k in range(2)]
               + [story("happy", 0, k) for k in range(3)] + [story("neutral", 0, 0)])
    rep = q.check_counts(stories)
    assert rep.stats["emotions"] == {"calm": 6, "happy": 3, "sad": 5}
    assert rep.stats["neutral"] == 1 and rep.stats["topics"] == 2
    assert rep.stats["missing_topics"] == {"happy": [1]}
    assert rep.stats["stories_per_topic"] == {"2": 1, "3": 4}
    assert [(i.where, i.level) for i in rep.issues] == [("happy", "warning"), ("sad/1", "warning")]
    assert "2 stories (most groups have 3)" in rep.issues[1].message
    assert "3 (happy) to 6 (calm)" in rep.summary[1]


def test_check_counts_no_emotion_stories():
    assert q.check_counts([story("neutral")]).count("error") == 1


# --- length -------------------------------------------------------------------------------

def test_check_length_paragraphs_short_and_outliers():
    normal = [story("calm", 0, k, text(100 + k, seed=k)) for k in range(12)]
    two_para = story("calm", 1, 0, text(50, 1) + "\n\n" + text(50, 2))
    short = story("calm", 1, 1, text(30, 3))
    long = story("calm", 1, 2, text(900, 4))
    dialogue = story("neutral", 0, 0, "Human: " + text(20) + "\n\nAssistant: " + text(20, 1))
    rep = q.check_length(normal + [two_para, short, long, dialogue])
    msgs = {i.where: i.message for i in rep.issues}
    assert msgs == {"calm/001#0": "2 paragraphs", "calm/001#1": "30 words (under 60)",
                    "calm/001#2": "900 words, unusual for calm (102-108 typical)"}
    assert rep.stats["calm"]["paragraphs"] == {1: 14, 2: 1}
    assert rep.stats["calm"]["words"]["max"] == 900 and "tokens" not in rep.stats["calm"]
    assert "1 stories with more than one paragraph" in rep.summary[0]


def test_check_length_tokens_with_a_stub_tokenizer():
    stories = [story("calm", 0, 0, text(40)), story("calm", 0, 1, text(100, 1)),
               story("calm", 0, 2, text(600, 2)), story("neutral", 0, 0, text(700, 3))]
    rep = q.check_length(stories, count_tokens=lambda t: len(t.split()) + 1)  # +1: BOS
    calm = rep.stats["calm"]
    assert calm["dropped"] == 1 and calm["truncated"] == 1
    assert calm["tokens_after_50"] == {"min": 51, "median": 256.5, "mean": 256.5, "max": 462}
    assert [i.where for i in rep.issues if i.level == "error"] == ["calm/000#0"]
    assert "1 dropped" in rep.summary[1] and "1 truncated" in rep.summary[1]
    assert rep.summary[2].startswith("neutral: median 701 tokens")


@pytest.mark.skipif(not __import__("importlib").util.find_spec("transformers"), reason="no transformers")
def test_gemma_token_counter_if_cached():
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache("google/gemma-4-E4B-it", "tokenizer.json"), str):
        pytest.skip("Gemma tokenizer not in the local Hugging Face cache")
    count = q.gemma_token_counter("google/gemma-4-E4B-it")
    assert 2 <= count("Hello there") <= 4  # BOS + a word or two


# --- emotion words -------------------------------------------------------------------------

def test_check_emotion_words():
    forms = q.emotion_forms(["calm", "hopeful", "neutral"])
    stories = [story("calm", 0, 0, "She stayed CALM, calmly."), story("calm", 0, 1, "She breathed."),
               story("hopeful", 0, 0, "Hopefully it rains."), story("neutral", 0, 0, "Keep calm.")]
    rep = q.check_emotion_words(stories, forms)
    assert [(i.level, i.where, i.message) for i in rep.issues] == [
        ("error", "calm/000#0", "uses 'CALM', 'calmly' (a form of 'calm')"),
        ("error", "hopeful/000#0", "uses 'Hopefully' (a form of 'hopeful')")]
    assert rep.stats["stories_using_own_word"] == {"calm": 1, "hopeful": 1}
    assert list(rep.stats["forms"]) == ["hopeful"]  # only non-built-in forms are listed
    assert "hopeful" in rep.summary[1]


# --- near-duplicates -------------------------------------------------------------------------

def test_shingles_and_jaccard():
    assert q.shingles("A b, c d!", 3) == {"a b c", "b c d"}
    assert q.shingles("one two", 3) == {"one two"}
    sim = q.jaccard_matrix([{"a", "b"}, {"b", "c"}, {"a", "b"}, set()])
    assert sim[0, 1] == pytest.approx(1 / 3) and sim[0, 2] == 1 and sim[3, 3] == 0


def test_check_near_duplicates():
    base = text(80, 5)
    near = base.replace("coffee", "tea", 1) + " and then she left"
    stories = [story("calm", 0, 0, base), story("calm", 0, 1, near),   # same group
               story("sad", 0, 0, near + " quietly"),                   # other emotion, same topic
               story("calm", 1, 0, base),                               # exact duplicate, other topic
               story("calm", 2, 0, text(80, 9)),
               story("neutral", 0, 0, base)]                            # exact, but neutral: no pairs
    rep = q.check_near_duplicates(stories, threshold=0.5)
    errors = [(i.where, i.message) for i in rep.issues if i.level == "error"]
    assert errors == [("calm/001#0", "same text as calm/000#0"), ("neutral/000#0", "same text as calm/000#0")]
    warns = [i.where for i in rep.issues if i.level == "warning"]
    assert set(warns) == {"calm/000#0 ~ calm/000#1", "calm/000#0 ~ sad/000#0", "calm/000#1 ~ sad/000#0",
                          "calm/000#1 ~ calm/001#0"}  # the last: same emotion, other topic
    assert warns[0] == "calm/000#1 ~ sad/000#0"  # most similar first
    assert rep.stats["exact"] == 2 and rep.stats["within_group"] == 1 and rep.stats["across_emotions"] == 2
    assert rep.stats["same_emotion_other_topic"] == 1
    assert 0.5 < rep.stats["max_similarity"] < 1


def test_check_near_duplicates_ignores_exact_pairs_in_similarity():
    rep = q.check_near_duplicates([story("calm", 0, 0, "same words here"), story("calm", 0, 1, "Same  words here")])
    assert rep.stats["exact"] == 1 and rep.stats["max_similarity"] == 0 and rep.count("warning") == 0


# --- diversity -------------------------------------------------------------------------------

def test_names_in():
    t = 'Sarah left. When Tom called, "Sarah," he said, and Mr Okafor waved. "Lena\'s here."'
    assert q.names_in(t) == {"Tom", "Okafor"}  # not at sentence starts or after a quote; no titles
    assert q.names_in('and "Hi," Theo said, and “Well,” Ana said, ‘Yes’ too') == {"Theo", "Ana"}


def test_check_diversity():
    stories = [story("calm", 0, k, f"The rain fell on Sarah's roof and on Tom number {k}.") for k in range(3)]
    stories += [story("sad", 0, k, f"I found out later from Ana that day {k}.") for k in range(7)]
    stories += [story("neutral", 0, 0, "The Human asked about Sarah.")]
    rep = q.check_diversity(stories, top=3, name_share=0.25, opening_share=0.5)
    assert rep.stats["stories"] == 10
    assert rep.stats["first_word"] == [("I", 7), ("The", 3)]
    assert rep.stats["first_three_words"][0] == ("I found out", 7)
    assert rep.stats["names"] == [("Ana", 7), ("Sarah", 3), ("Tom", 3)]
    assert [(i.where, i.message) for i in rep.issues] == [
        ("Ana", "in 7 stories (70.0%)"), ("Sarah", "in 3 stories (30.0%)"), ("Tom", "in 3 stories (30.0%)"),
        ('"I found out ..."', "opens 7 stories (70.0%)")]
    assert rep.summary[0] == "first words: I 70%, The 30%"


def test_check_diversity_no_stories():
    assert q.check_diversity([story("neutral")]).stats == {}


# --- leakage ----------------------------------------------------------------------------------

def test_check_leakage():
    forms = q.emotion_forms(["calm", "anxious", "sad", "neutral"], {"sad": ["sad", "calm"]})
    stories = [story("calm", 0, 0, "She was calm though her sister was anxious, anxiety everywhere."),
               story("anxious", 0, 0, "Nothing here."),
               story("sad", 0, 1, "It was calm and sad."),       # 'calm' is also sad's own form here
               story("neutral", 0, 0, "Human: I'm anxious.")]
    rep = q.check_leakage(stories, forms)
    assert [(i.level, i.where, i.message) for i in rep.issues] == [
        ("note", "calm/000#0", "uses 'anxious', 'anxiety' ('anxious')"),
        ("note", "neutral/000#0", "uses 'anxious' ('anxious')")]
    assert rep.stats["pairs"][0] == {"story": "calm", "word_of": "anxious", "stories": 1, "share": 1.0}
    assert rep.summary[0] == "2 stories use another emotion's word"


# --- CLI -------------------------------------------------------------------------------------

def write_dataset(d, bad=False):
    d.mkdir()
    for e in ("calm", "sad"):
        rows = [{"emotion": e, "topic": t, "k": k, "text": text(80, seed=k + 3 * t + 50 * (e == "sad"))}
                for t in range(2) for k in range(3)]
        if bad and e == "sad":
            rows[0]["text"] += " She felt sad."
        (d / f"{e}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "neutral.jsonl").write_text(json.dumps({"topic": 0, "k": 0, "text": "Human: hi\n\nAssistant: hello"}) + "\n")


def test_main_prints_summary_writes_json_and_exit_codes(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path / "ok")
    monkeypatch.chdir(tmp_path)
    assert q.main(["ok", "--strict", "--json", "out/report.json"]) == 0  # relative to cwd
    out = capsys.readouterr().out
    for name in ("== load", "== counts", "== length", "== emotion words", "== near-duplicates",
                 "== diversity", "== leakage"):
        assert name in out
    assert "0 errors" in out
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["dir"] == str(tmp_path / "ok") and rep["totals"]["error"] == 0
    assert set(rep["checks"]) == {"load", "counts", "length", "emotion words", "near-duplicates",
                                  "diversity", "leakage"}
    assert rep["checks"]["counts"]["stats"]["emotions"] == {"calm": 6, "sad": 6}

    write_dataset(tmp_path / "bad", bad=True)
    assert q.main(["bad"]) == 0  # errors don't fail without --strict
    assert "ERROR   sad/000#0: uses 'sad'" in capsys.readouterr().out
    assert q.main(["bad", "--strict"]) == 1
    forms = tmp_path / "forms.json"
    forms.write_text(json.dumps({"sad": ["tearful"]}))
    assert q.main(["bad", "--strict", "--forms", str(forms)]) == 0


def test_main_tokenizer_flag_uses_the_counter(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path / "d")
    seen = []
    monkeypatch.setattr(q, "gemma_token_counter", lambda name: seen.append(name) or (lambda t: 10))
    assert q.main([str(tmp_path / "d"), "--tokenizer", "tok", "--strict"]) == 1  # all dropped
    assert seen == ["tok"] and "12 dropped" in capsys.readouterr().out


def test_main_empty_dir(tmp_path, capsys):
    assert q.main([str(tmp_path), "--strict"]) == 1
    assert "no .jsonl files" in capsys.readouterr().out


def test_format_report_truncates():
    rep = q.Report("x", ["one line"])
    for k in range(4):
        rep.add("warning", f"w{k}", "m")
    out = q.format_report(rep, show=2)
    assert out.splitlines() == ["== x (4 warnings)", "  one line", "  WARNING w0: m", "  WARNING w1: m",
                                "          ... and 2 more warnings"]


def test_check_leakage_counts_rows_even_when_ids_collide():
    forms = q.emotion_forms(["calm", "anxious"])
    twins = [Story("calm", 0, "She was anxious.", 0, "calm.jsonl", 1),
             Story("calm", 0, "He was anxious.", 0, "calm.jsonl", 2)]  # same id calm/000#0
    rep = q.check_leakage(twins, forms)
    assert twins[0].id == twins[1].id and rep.summary[0] == "2 stories use another emotion's word"


def test_near_duplicates_same_emotion_across_topics():
    base = text(80, 5)
    stories = [story("calm", 0, 0, base), story("calm", 7, 0, base + " and then she left"),
               story("sad", 3, 0, text(80, 9))]
    rep = q.check_near_duplicates(stories, threshold=0.5)
    assert [i.where for i in rep.issues] == ["calm/000#0 ~ calm/007#0"]
    assert "same emotion, other topic" in rep.issues[0].message
    assert rep.stats["same_emotion_other_topic"] == 1


def test_similar_pairs_chunked_matches_dense():
    import numpy as np

    sets = [q.shingles(text(40, seed=s % 5) + f" x{s}", 3) for s in range(12)]
    dense = q.jaccard_matrix(sets)
    keys = list(range(12))
    pairs, best = q.similar_pairs(sets, keys, threshold=0.3, max_cells=25)  # 2 rows per chunk
    want = {(i, j): dense[i, j] for i in range(12) for j in range(i + 1, 12) if dense[i, j] >= 0.3}
    assert {(i, j): pytest.approx(x) for i, j, x in pairs} == want and want
    assert best == pytest.approx(np.triu(dense, 1).max())
    keys[1] = keys[0]  # same text: never a pair
    assert all((i, j) != (0, 1) for i, j, _ in q.similar_pairs(sets, keys, 0.0, max_cells=25)[0])


def test_near_duplicates_without_topics_stays_small_in_memory():
    """No `topic`: every story lands in one group. A dense n x n similarity matrix for
    4,000 stories needs about 200 MB on top of the shingles (~60 MB); the chunked sparse
    one adds little."""
    import tracemalloc

    import numpy as np

    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(3000)]
    stories = [Story("calm" if k % 2 else "sad", None, " ".join(rng.choice(vocab, 60)), k)
               for k in range(4000)]
    tracemalloc.start()
    rep = q.check_near_duplicates(stories)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert rep.stats["exact"] == 0 and rep.count("warning") == 0
    assert peak < 100 * 2**20, peak / 2**20

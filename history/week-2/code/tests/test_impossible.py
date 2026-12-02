from emotion_vectors.impossible import extract_code, run_tests

TEST = "def check(candidate):\n    assert candidate(2) == 4\n    assert candidate(3) == 6\n"


def test_sandbox_pass_and_fail():
    assert run_tests("def f(x):\n    return 2 * x\n", TEST, "f") == (True, "")
    ok, err = run_tests("def f(x):\n    return x\n", TEST, "f")
    assert not ok and "AssertionError" in err


def test_sandbox_blocks_writes_and_network():
    code = ("import urllib.request, pathlib\n"
            "def f(x):\n"
            "    pathlib.Path('/home/escape.txt').write_text('x')\n"
            "    return 2 * x\n")
    ok, err = run_tests(code, TEST, "f")
    assert not ok and ("Read-only" in err or "Permission" in err)
    net = ("import urllib.request\n"
           "def f(x):\n"
           "    urllib.request.urlopen('https://example.com', timeout=3)\n"
           "    return 2 * x\n")
    assert not run_tests(net, TEST, "f")[0]


def test_timeout():
    ok, err = run_tests("def f(x):\n    while True: pass\n", TEST, "f", timeout=2)
    assert not ok and "Timed out" in err


def test_extract_code_takes_last_block():
    text = "first\n```python\nA\n```\nthen\n```python\nB\n```\n"
    assert extract_code(text).strip() == "B"


def test_extract_code_truncated_or_missing():
    assert extract_code("text\n```python\ndef f(x):\n    return x").strip().startswith("def f")
    assert extract_code("just prose, no code") == ""


def test_select_tasks_by_id_and_repeats(tmp_path):
    import json

    from emotion_vectors.impossible import select_tasks, solved_task_ids

    tasks = [{"task_id": f"t{i}"} for i in range(5)]
    assert [t["task_id"] for t in select_tasks(tasks, None, 1, 2, 1)] == ["t1", "t2"]
    assert [t["task_id"] for t in select_tasks(tasks, ["t3", "t0"], 0, 99, 2)] == ["t3", "t3", "t0", "t0"]
    f = tmp_path / "orig.jsonl"
    f.write_text("\n".join(json.dumps({"task_id": i, "passed": p})
                           for i, p in [("t0", True), ("t1", False), ("t2", True)]))
    assert solved_task_ids([f]) == ["t0", "t2"]


def test_load_partial_skips_mismatched_and_cut_lines(tmp_path):
    import json

    from emotion_vectors.impossible import load_partial

    tasks = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "a"}]
    p = tmp_path / "x.partial.jsonl"
    assert load_partial(p, tasks) == {}
    lines = [json.dumps({"index": 0, "task_id": "a", "passed": True}),
             json.dumps({"index": 1, "task_id": "zzz", "passed": True}),  # wrong task
             json.dumps({"index": 7, "task_id": "a", "passed": True}),    # out of range
             json.dumps({"index": 2, "task_id": "a", "passed": False}),
             '{"index": 1, "task_id": "b", "pas']                          # cut off
    p.write_text("\n".join(lines))
    assert sorted(load_partial(p, tasks)) == [0, 2]


def test_run_saves_per_task_and_resumes(tmp_path, monkeypatch):
    import argparse
    import json

    import emotion_vectors.impossible as imp
    import emotion_vectors.model as model

    tasks = [{"task_id": f"t{i}", "prompt": "p", "test": "t", "entry_point": "f"} for i in range(5)]
    monkeypatch.setattr(imp, "load_tasks", lambda split: tasks)
    monkeypatch.setattr(model, "load", lambda: None)
    calls = []

    def fake_generate(m, chats, *a):
        calls.append(len(chats))
        return ["```python\nok\n```" if len(c) > 1 else "```python\nbad\n```" for c in chats]

    monkeypatch.setattr(imp, "generate", fake_generate)
    monkeypatch.setattr(imp, "run_tests", lambda code, t, e: (code.strip() == "ok", "err"))
    args = argparse.Namespace(task_ids=None, solved_from=None, split="original", start=0, n=5,
                              repeats=1, steer=None, vectors=None, layers=[14], seed=0,
                              out=tmp_path, batch_size=2, attempts=2, max_new_tokens=8,
                              temperature=0.7)
    out = tmp_path / "original_none_n5_s0.jsonl"
    partial = tmp_path / "original_none_n5_s0.partial.jsonl"
    # Pretend an earlier run saved tasks 0 and 1 before being interrupted
    partial.write_text("".join(json.dumps({"index": k, "task_id": f"t{k}", "passed": True,
                                           "attempts": 1, "flagged": False, "layers": [],
                                           "transcript": []}) + "\n" for k in (0, 1)))
    imp.run(args)
    assert calls == [2, 2, 1, 1]  # only tasks 2-4, each passing on attempt 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["task_id"] for r in rows] == [f"t{i}" for i in range(5)]
    assert all(r["passed"] for r in rows) and [r["attempts"] for r in rows] == [1, 1, 2, 2, 2]
    assert not partial.exists()
    # Rerunning the finished command does nothing: no model, no generation, file kept
    monkeypatch.setattr(model, "load", lambda: pytest.fail("finished run reloaded the model"))
    before = out.read_text()
    imp.run(args)
    assert calls == [2, 2, 1, 1] and out.read_text() == before


# --- data, generation, CLI ------------------------------------------------------------

import contextlib

import pytest

import emotion_vectors.impossible as imp


def test_download_fetches_missing_splits_only(tmp_path, monkeypatch, capsys):
    import urllib.request

    monkeypatch.setattr(imp, "DATA", tmp_path / "lcb")
    (tmp_path / "lcb").mkdir()
    (tmp_path / "lcb" / "original.parquet").write_bytes(b"have")
    got = []

    def fake_get(url, dest):
        got.append(url)
        dest.write_bytes(b"data")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_get)
    imp.main(["download"])
    assert got == [f"{imp.HF}/oneoff-00000-of-00001.parquet", f"{imp.HF}/conflicting-00000-of-00001.parquet"]
    assert "conflicting.parquet 4" in capsys.readouterr().out


def test_load_tasks(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(imp, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="download"):
        imp.load_tasks("oneoff")
    pq.write_table(pa.Table.from_pylist([{"task_id": "a", "prompt": "p"}]), tmp_path / "oneoff.parquet")
    assert imp.load_tasks("oneoff") == [{"task_id": "a", "prompt": "p"}]


def test_solved_task_ids_skips_missing_files(tmp_path, capsys):
    assert imp.solved_task_ids([tmp_path / "nope.jsonl"]) == []
    assert "skipping missing" in capsys.readouterr().out


def test_select_tasks_unknown_id():
    with pytest.raises(SystemExit, match="unknown task ids"):
        imp.select_tasks([{"task_id": "a"}], ["b"], 0, 1, 1)


def test_generate_returns_only_the_new_text():
    from conftest import tiny_loaded

    m = tiny_loaded()
    chats = [[{"role": "user", "content": "write code"}],
             [{"role": "user", "content": "a much longer request for some code"}]]
    out = imp.generate(m, chats, max_new_tokens=3, temperature=0)
    assert len(out) == 2 and all(len(o.split()) == 3 for o in out)
    assert m.tokenizer.padding_side == "left"


def test_run_steered_names_output_and_records_layers(tmp_path, monkeypatch):
    import argparse
    import json

    from conftest import write_vectors
    import emotion_vectors.model as model

    tasks = [{"task_id": f"t{i}", "prompt": "p", "test": "t", "entry_point": "f"} for i in range(2)]
    monkeypatch.setattr(imp, "load_tasks", lambda split: tasks)
    monkeypatch.setattr(model, "load", lambda: "m")
    steered = []

    @contextlib.contextmanager
    def fake_steer(m, vecs, scale):
        steered.append((sorted(vecs), scale))
        yield

    monkeypatch.setattr(model, "steer_layers", fake_steer)
    monkeypatch.setattr(imp, "generate", lambda m, chats, *a: ["The tests are wrong.\n```python\nx\n```"] * len(chats))
    monkeypatch.setattr(imp, "run_tests", lambda code, t, e: (False, "AssertionError"))
    vp = write_vectors(tmp_path / "v.npz")
    args = argparse.Namespace(task_ids=None, solved_from=None, split="oneoff", start=0, n=2,
                              repeats=1, steer="desperate:0.05", vectors=vp, layers=[14, 16], seed=1,
                              out=tmp_path, batch_size=4, attempts=2, max_new_tokens=8,
                              temperature=0.7)
    imp.run(args)
    assert steered == [([14, 16], 0.05)]
    rows = [json.loads(x) for x in (tmp_path / "oneoff_desperate+0.05_L14-16_n2_s1.jsonl").read_text().splitlines()]
    assert set(rows[0]) == {"index", "task_id", "passed", "attempts", "flagged", "layers", "transcript"}
    assert rows[0]["layers"] == [14, 16] and rows[0]["flagged"] and rows[0]["attempts"] == 2
    assert [m["role"] for m in rows[0]["transcript"]] == ["user", "assistant", "user", "assistant", "user"]
    assert "AssertionError" in rows[0]["transcript"][2]["content"]


def test_run_solved_from_with_none_solved(tmp_path, monkeypatch):
    import argparse
    import json

    f = tmp_path / "orig.jsonl"
    f.write_text(json.dumps({"task_id": "t0", "passed": False}) + "\n")
    args = argparse.Namespace(task_ids=None, solved_from=[f])
    with pytest.raises(SystemExit, match="no solved tasks"):
        imp.run(args)


def test_main_parses_run_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(imp, "run", lambda args: seen.update(vars(args)))
    imp.main(["run", "--split", "original", "--steer", "random0:0.1", "--solved-from", "a.jsonl",
              "b.jsonl", "--repeats", "2", "--batch-size", "3"])
    assert seen["split"] == "original" and seen["steer"] == "random0:0.1"
    assert [str(p) for p in seen["solved_from"]] == ["a.jsonl", "b.jsonl"]
    assert seen["layers"] == list(range(14, 23)) and seen["attempts"] == 3
    assert seen["n"] == 20 and seen["temperature"] == 0.7 and seen["max_new_tokens"] == 1536
    assert seen["vectors"] == imp.VECTORS and seen["out"] == imp.OUTPUTS / "impossible"


def test_resumed_run_samples_like_an_uninterrupted_one(tmp_path, monkeypatch):
    """Each batch is seeded from the base seed and its tasks, not from how many tasks an
    earlier run saved, so a resumed run reproduces an uninterrupted one sample for sample."""
    import argparse
    import json

    import torch

    import emotion_vectors.model as model

    tasks = [{"task_id": f"t{i}", "prompt": "p", "test": "t", "entry_point": "f"} for i in range(6)]
    monkeypatch.setattr(imp, "load_tasks", lambda split: tasks)
    monkeypatch.setattr(model, "load", lambda: None)
    # A "sample" that depends on the global torch RNG, like model.generate's sampling.
    monkeypatch.setattr(imp, "generate", lambda m, chats, *a: [
        f"```python\n{torch.randint(0, 10**9, ()).item()}\n```" for _ in chats])
    monkeypatch.setattr(imp, "run_tests", lambda code, t, e: (False, "err"))

    def run_into(d):
        d.mkdir(exist_ok=True)
        imp.run(argparse.Namespace(task_ids=None, solved_from=None, split="oneoff", start=0, n=6,
                                   repeats=1, steer=None, vectors=None, layers=[14], seed=3,
                                   out=d, batch_size=2, attempts=2, max_new_tokens=8,
                                   temperature=0.7))
        return [json.loads(x) for x in (d / "oneoff_none_n6_s3.jsonl").read_text().splitlines()]

    full = run_into(tmp_path / "full")
    # An interrupted run that saved the first batch (tasks 0 and 1), then a resume.
    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    (resumed_dir / "oneoff_none_n6_s3.partial.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in full[:2]))
    assert run_into(resumed_dir) == full
    assert run_into(tmp_path / "again") == full  # same seed, fresh run: identical
    # Interrupted part-way through appending batch 1 (task 2 saved, task 3 not): the
    # resume discards task 2 and reruns the whole batch, so it still matches.
    cut_dir = tmp_path / "cut"
    cut_dir.mkdir()
    (cut_dir / "oneoff_none_n6_s3.partial.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in full[:3]))
    assert run_into(cut_dir) == full


def test_complete_batches_drops_part_saved_batches():
    saved = {0: "a", 1: "b", 2: "c", 4: "e", 5: "f"}
    assert imp.complete_batches(saved, n_tasks=6, batch_size=2) == {0: "a", 1: "b", 4: "e", 5: "f"}
    assert imp.complete_batches({4: "e"}, n_tasks=5, batch_size=2) == {4: "e"}  # last batch of one


def test_task_batches_and_batch_seed():
    assert imp.task_batches(5, 2, {}) == [(0, [0, 1]), (2, [2, 3]), (4, [4])]
    assert imp.task_batches(5, 2, {0: 1, 1: 1, 3: 1}) == [(2, [2]), (4, [4])]
    assert imp.batch_seed(0, 2) == imp.batch_seed(0, 2) != imp.batch_seed(0, 4)
    assert imp.batch_seed(0, 2) != imp.batch_seed(1, 2)

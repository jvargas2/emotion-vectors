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

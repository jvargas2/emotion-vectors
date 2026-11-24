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

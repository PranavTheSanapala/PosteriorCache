from posteriorcache.demo import FAQ, demo_workload, format_report, local_client, main, run_demo


def test_workload_is_deterministic_and_mixed():
    a = demo_workload(300, seed=1)
    b = demo_workload(300, seed=1)
    assert [r.body for r in a] == [r.body for r in b]
    kinds = {r.kind for r in a}
    assert kinds == {"faq", "paraphrase", "unique"}
    assert any(r.body.get("stream") for r in a)
    faq = [r for r in a if r.kind == "faq"]
    assert all(r.body["messages"][1]["content"] in FAQ for r in faq)
    assert all(r.body["temperature"] == 0 for r in a)


def test_demo_avoids_most_backend_calls():
    workload = demo_workload(120, seed=0)
    with local_client(time_scale=0) as client:
        res = run_demo(client, workload)
    assert res.requests == 120 and res.errors == 0
    assert sum(res.outcomes.values()) == 120
    assert res.outcomes["hit"] > res.outcomes["miss"]
    assert res.outcomes["semantic"] > 0
    # every unique question must miss, and repeats must not
    unique = sum(r.kind == "unique" for r in workload)
    assert unique <= res.backend_calls < 120 - res.outcomes["hit"] + 1
    assert res.avoided_frac > 0.5
    assert res.stats["gateway"]["saved_tokens"] > 0
    report = format_report(res)
    assert "never reached the model" in report and "| hit |" in report


def test_cli_runs_in_process(capsys):
    main(["--requests", "40", "--time-scale", "0"])
    out = capsys.readouterr().out
    assert "Sent 40 chat requests" in out
    assert "dollars saved" in out

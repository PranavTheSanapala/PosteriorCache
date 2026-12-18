from posteriorcache.cli import build_parser, format_table, main, run


def test_run_returns_all_policies():
    args = build_parser().parse_args(["--requests", "100", "--rate", "4"])
    results = run(args)
    assert set(results) == {
        "static",
        "continuous",
        "continuous+lru",
        "lpm+lru",
        "sjf+lru",
        "slo-edf+lru",
        "continuous+lru+posterior",
        "continuous+posterior-evict",
    }
    assert results["continuous+lru"].cache_hit_rate > 0
    assert 0 <= results["slo-edf+lru"].slo_attainment <= 1


def test_main_prints_table(capsys):
    main(["--requests", "50"])
    out = capsys.readouterr().out
    assert "policy" in out and "continuous+lru" in out
    assert len(out.strip().splitlines()) == 10


def test_format_table_aligns_columns():
    args = build_parser().parse_args(["--requests", "50"])
    lines = format_table(run(args)).splitlines()
    assert len({len(line) for line in lines}) == 1


def test_sessions_workload_adds_radix_policy():
    args = build_parser().parse_args(["--workload", "sessions", "--sessions", "40", "--rate", "1"])
    results = run(args)
    assert {"continuous+radix", "continuous+blockhash"} <= set(results)
    assert results["continuous+radix"].cache_hit_rate > results["continuous+lru"].cache_hit_rate


def test_posterior_admission_beats_lru_with_one_off_traffic():
    args = build_parser().parse_args(
        ["--requests", "1500", "--prefixes", "16", "--one-off-frac", "0.5", "--seed", "5"]
    )
    results = run(args)
    assert (
        results["continuous+lru+posterior"].cache_hit_rate
        > results["continuous+lru"].cache_hit_rate
    )
    assert (
        results["continuous+posterior-evict"].cache_hit_rate
        > results["continuous+lru"].cache_hit_rate
    )


def test_kv_capacity_flag():
    args = build_parser().parse_args(["--requests", "100", "--kv-capacity", "16384"])
    assert args.kv_capacity == 16384
    assert run(args)["continuous"].n == 100


def test_spec_adaptive_flag_runs():
    args = build_parser().parse_args(
        ["--requests", "60", "--rate", "2", "--spec-adaptive", "--spec-k", "6"]
    )
    results = run(args)
    assert results["continuous"].throughput_tok_s > 0


def test_spec_per_request_flag_runs():
    args = build_parser().parse_args(["--requests", "60", "--rate", "2", "--spec-per-request"])
    assert run(args)["continuous"].throughput_tok_s > 0


def test_spec_max_slowdown_flag_runs():
    args = build_parser().parse_args(
        ["--requests", "60", "--rate", "2", "--spec-per-request", "--spec-max-slowdown", "0.1"]
    )
    assert args.spec_max_slowdown == 0.1
    assert run(args)["continuous"].throughput_tok_s > 0

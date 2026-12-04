"""Cross-platform benchmark metadata and validation of the CLI's size arguments."""
from __future__ import annotations

import sys
import types

import pytest

from conftest import POLICY_PATH, ROOT
from voiceguard import bench
from voiceguard.bench import _peak_rss_mb, run_bench
from voiceguard.cli import DEFAULT_ALL_BENCH_N, build_parser

PRICING_PATH = ROOT / "config" / "pricing.yaml"


def _fake_resource(maxrss: int | None = None, error: Exception | None = None) -> types.ModuleType:
    mod = types.ModuleType("resource")
    mod.RUSAGE_SELF = 0

    def getrusage(_who):
        if error is not None:
            raise error
        return types.SimpleNamespace(ru_maxrss=maxrss)

    mod.getrusage = getrusage
    return mod


# ---------------------------------------------------------------- peak RSS
def test_peak_rss_is_reported_on_this_platform():
    value = _peak_rss_mb()
    assert isinstance(value, float) and value > 0


@pytest.mark.parametrize(("platform", "maxrss"), [("linux", 200 * 1024), ("darwin", 200 * 1024 * 1024)])
def test_peak_rss_units_follow_the_platform(monkeypatch, platform, maxrss):
    # ru_maxrss is KiB on Linux but bytes on macOS; both must come out as 200 MiB.
    monkeypatch.setitem(sys.modules, "resource", _fake_resource(maxrss))
    monkeypatch.setattr(sys, "platform", platform)
    assert _peak_rss_mb() == 200.0


@pytest.mark.parametrize("fake", [_fake_resource(0), _fake_resource(error=OSError("unsupported"))])
def test_unreportable_peak_rss_is_none(monkeypatch, fake):
    monkeypatch.setitem(sys.modules, "resource", fake)
    assert _peak_rss_mb() is None


def test_missing_resource_module_falls_back_to_windows_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)          # makes `import resource` raise ImportError
    monkeypatch.setattr(bench, "_peak_rss_mb_windows", lambda: 42.0)
    assert _peak_rss_mb() == 42.0


def test_windows_probe_is_none_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert bench._peak_rss_mb_windows() is None


@pytest.mark.skipif(sys.platform != "win32", reason="needs the Windows psapi API")
def test_windows_probe_reports_peak_working_set():
    value = bench._peak_rss_mb_windows()
    assert isinstance(value, float) and value > 0


# ---------------------------------------------------------------- benchmark sizes
def test_bench_n_default_and_env_override(monkeypatch):
    monkeypatch.delenv("BENCH_N", raising=False)
    assert build_parser().parse_args(["all"]).bench_n == DEFAULT_ALL_BENCH_N
    for env, expected in (("1234", 1234), (" 77 ", 77), ("", DEFAULT_ALL_BENCH_N), ("   ", DEFAULT_ALL_BENCH_N)):
        monkeypatch.setenv("BENCH_N", env)
        assert build_parser().parse_args(["all"]).bench_n == expected
    monkeypatch.setenv("BENCH_N", "999")
    assert build_parser().parse_args(["all", "--bench-n", "10"]).bench_n == 10   # flag beats env


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "1.5", "1e3"])
def test_invalid_bench_n_env_is_a_usage_error(monkeypatch, capsys, bad):
    monkeypatch.setenv("BENCH_N", bad)
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["all"])
    assert exc.value.code == 2
    assert "positive integer" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["all", "--n", "0"], ["all", "--bench-n", "x"], ["all", "--judge-sample", "-1"],
                                  ["bench", "--n", "0"], ["bench", "--judge-sample", "0"]])
def test_invalid_size_flags_are_usage_errors(monkeypatch, argv):
    monkeypatch.delenv("BENCH_N", raising=False)
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"n": -1}, {"n": True}, {"n": 2.5}, {"judge_sample": 0}])
def test_run_bench_rejects_bad_sizes(cfg, kwargs):
    with pytest.raises(ValueError):
        run_bench(str(POLICY_PATH), cfg, str(PRICING_PATH), **kwargs)


def test_outputs_use_lf_line_endings_on_every_os(tmp_path, monkeypatch):
    # Text mode writes CRLF on Windows; every output must be byte-identical across platforms.
    from voiceguard.cli import main
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    main(["generate", "--n", "30", "--seed", "3", "--out", str(tmp_path / "d")])
    main(["audit", "--input", str(tmp_path / "d" / "calls.jsonl"), "--out", str(tmp_path / "o"), "--workers", "1"])
    written = [tmp_path / "d" / "calls.jsonl", tmp_path / "d" / "labels.jsonl",
               *(tmp_path / "o" / name for name in ("verdicts.jsonl", "summary.json", "report.html"))]
    for path in written:
        data = path.read_bytes()
        assert data and b"\r" not in data, path.name


def test_small_benchmark_runs_end_to_end(cfg):
    res = run_bench(str(POLICY_PATH), cfg, str(PRICING_PATH), n=40, judge_sample=5, judge_latency_ms=1.0)
    assert res["data"]["generated_calls"] == 40
    assert all(r["calls"] == 40 for r in res["rule_layer"].values())
    assert isinstance(res["environment"]["peak_rss_mb"], float) and res["environment"]["peak_rss_mb"] > 0
    assert res["projection"]["1x"]["judge_cost_usd_per_day"]

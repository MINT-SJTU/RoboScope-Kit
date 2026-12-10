# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Mirror auto-detection, override precedence, no_proxy handling, and build CLI integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit import cli, mirrors
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.mirrors import ProbeResult


def _fake_probe(table: dict[str, ProbeResult], recorded: list[tuple[str, dict[str, str]]] | None = None):
    def probe(url: str, proxies: dict[str, str], timeout_s: float) -> ProbeResult:
        if recorded is not None:
            recorded.append((url, dict(proxies)))
        return table.get(url, ProbeResult(ok=False, error="unconfigured"))

    return probe


def test_every_buildable_benchmark_has_mirror_channels():
    assert set(mirrors.BENCHMARK_MIRROR_CHANNELS) == set(cli.BUILDABLE_BENCHMARKS)
    assert BenchmarkName.TOY not in mirrors.BENCHMARK_MIRROR_CHANNELS


def test_fast_direct_upstream_keeps_defaults_without_probing_mirrors(tmp_path):
    recorded: list[tuple[str, dict[str, str]]] = []
    table = {
        url: ProbeResult(ok=True, latency_s=0.08, status=200)
        for url in mirrors.UPSTREAM_PROBES.values()
    }
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.ROBODOJO,
        {},
        cache_dir=tmp_path / "mirrors",
        probe=_fake_probe(table, recorded),
    )
    assert selection.env_updates == {}
    assert selection.selected == {}
    assert selection.format_notice(BenchmarkName.ROBODOJO) is None
    probed_urls = {url for url, _ in recorded}
    assert probed_urls == {
        mirrors.UPSTREAM_PROBES["pypi"],
        mirrors.UPSTREAM_PROBES["conda"],
        mirrors.UPSTREAM_PROBES["github"],
        mirrors.UPSTREAM_PROBES["huggingface"],
    }


def test_unreachable_upstream_selects_fastest_domestic_mirrors(tmp_path):
    table = {
        mirrors.UPSTREAM_PROBES["pypi"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["pytorch"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["python_standalone"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["github"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["conda"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["huggingface"]: ProbeResult(ok=False, error="reset"),
        "https://mirrors.cloud.tencent.com/pypi/simple/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://pypi.tuna.tsinghua.edu.cn/simple/": ProbeResult(ok=True, latency_s=0.09, status=200),
        "https://mirrors.nju.edu.cn/pytorch/whl/cpu/torch/": ProbeResult(ok=True, latency_s=0.05, status=200),
        "https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/torch/": ProbeResult(
            ok=True, latency_s=0.11, status=200
        ),
        "https://registry.npmmirror.com/-/binary/python-build-standalone/": ProbeResult(
            ok=True, latency_s=0.05, status=200
        ),
        f"https://edgeone.gh-proxy.org/{mirrors._GITHUB_MIRROR_PROBE_PATH}": ProbeResult(
            ok=True, latency_s=0.08, status=200
        ),
        f"https://hk.gh-proxy.org/{mirrors._GITHUB_MIRROR_PROBE_PATH}": ProbeResult(
            ok=True, latency_s=0.04, status=200
        ),
        "https://hf-mirror.com/": ProbeResult(ok=True, latency_s=0.06, status=200),
        "https://modelscope.cn/": ProbeResult(ok=True, latency_s=0.07, status=200),
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.05, status=200
        ),
        "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.12, status=200
        ),
    }

    rd = mirrors.configure_build_mirrors(
        BenchmarkName.ROBODOJO, {}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    assert rd.env_updates["PIP_INDEX_URL"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    assert rd.env_updates["UV_DEFAULT_INDEX"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    assert rd.env_updates["UV_INDEX_URL"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    assert rd.env_updates["ROBOSCOPE_GITHUB_MIRROR"] == "https://hk.gh-proxy.org"
    assert rd.env_updates["GIT_CONFIG_PARAMETERS"] == (
        "'url.https://hk.gh-proxy.org/https://github.com/.insteadOf=https://github.com/'"
    )
    assert rd.env_updates["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert rd.env_updates["ROBODOJO_ASSET_TRANSPORT"] == "modelscope"
    assert "no_proxy" not in rd.env_updates
    condarc = Path(rd.env_updates["CONDARC"])
    assert rd.env_updates["MAMBARC"] == str(condarc)
    assert condarc.is_file()
    condarc_text = condarc.read_text(encoding="utf-8")
    assert "conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud" in condarc_text
    assert "- https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main" in condarc_text
    assert "channel_priority: strict" in condarc_text
    notice = rd.format_notice(BenchmarkName.ROBODOJO)
    assert notice is not None and "\n" not in notice
    assert (
        "mirrors.cloud.tencent.com" in notice
        and "hk.gh-proxy.org" in notice
        and "hf-mirror.com" in notice
        and "--no-mirror" in notice
    )

    mw = mirrors.configure_build_mirrors(
        BenchmarkName.METAWORLD, {}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    assert mw.env_updates["UV_PYTHON_INSTALL_MIRROR"] == (
        "https://registry.npmmirror.com/-/binary/python-build-standalone"
    )
    assert "HF_ENDPOINT" not in mw.env_updates
    assert "CONDARC" not in mw.env_updates
    assert "ROBOSCOPE_PYTORCH_INDEX_BASE" not in mw.env_updates
    assert "ROBOSCOPE_GITHUB_MIRROR" not in mw.env_updates

    lib = mirrors.configure_build_mirrors(
        BenchmarkName.LIBERO, {}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    assert lib.env_updates["ROBOSCOPE_PYTORCH_INDEX_BASE"] == "https://mirrors.nju.edu.cn/pytorch/whl"
    assert lib.env_updates["ROBOSCOPE_GITHUB_MIRROR"] == "https://hk.gh-proxy.org"


def test_mirror_fallback_when_primary_candidate_fails(tmp_path):
    table = {
        mirrors.UPSTREAM_PROBES["pypi"]: ProbeResult(ok=False, error="timeout"),
        mirrors.UPSTREAM_PROBES["conda"]: ProbeResult(ok=False, error="timeout"),
        "https://mirrors.cloud.tencent.com/pypi/simple/": ProbeResult(ok=False, status=502, error="HTTP 502"),
        "https://pypi.tuna.tsinghua.edu.cn/simple/": ProbeResult(ok=True, latency_s=0.06, status=200),
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=False, error="timeout"
        ),
        "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.08, status=200
        ),
    }
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.LIBERO, {}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    assert selection.env_updates["PIP_INDEX_URL"] == "https://pypi.tuna.tsinghua.edu.cn/simple"
    assert Path(selection.env_updates["CONDARC"]).name == "condarc-ustc.yaml"


def test_degraded_upstream_switches_only_when_mirror_is_clearly_faster(tmp_path):
    table = {
        mirrors.UPSTREAM_PROBES["pypi"]: ProbeResult(ok=True, latency_s=0.9, status=200),
        mirrors.UPSTREAM_PROBES["conda"]: ProbeResult(ok=True, latency_s=0.9, status=200),
        # Clearly faster than 0.9 * 0.6 = 0.54 s -> switch.
        "https://mirrors.cloud.tencent.com/pypi/simple/": ProbeResult(ok=True, latency_s=0.05, status=200),
        # Not clearly faster than 0.9 * 0.6 -> keep upstream.
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.75, status=200
        ),
        "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=False, error="timeout"
        ),
    }
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.LIBERO, {}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    assert selection.env_updates["PIP_INDEX_URL"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    assert "CONDARC" not in selection.env_updates


_PYPI_BLOCKED = ("PIP_INDEX_URL", "UV_INDEX_URL", "UV_DEFAULT_INDEX")


@pytest.mark.parametrize(
    ("env_var", "value", "blocked_keys"),
    [
        ("PIP_INDEX_URL", "https://custom.example/simple", _PYPI_BLOCKED),
        ("UV_INDEX_URL", "https://custom.example/simple", _PYPI_BLOCKED),
        ("UV_DEFAULT_INDEX", "https://custom.example/simple", _PYPI_BLOCKED),
        ("ROBOSCOPE_PYPI_INDEX_URL", "https://custom.example/simple", ("PIP_INDEX_URL", "UV_INDEX_URL")),
        ("ROBOSCOPE_PYPI_INDEX", "https://custom.example/simple", ("PIP_INDEX_URL", "UV_INDEX_URL")),
        ("ROBOSCOPE_PYTORCH_INDEX_BASE", "https://custom.example/whl", ("ROBOSCOPE_PYTORCH_INDEX_BASE",)),
        (
            "ROBOSCOPE_GITHUB_MIRROR",
            "https://custom.example/gh",
            ("ROBOSCOPE_GITHUB_MIRROR", "GIT_CONFIG_PARAMETERS"),
        ),
        ("UV_PYTHON_INSTALL_MIRROR", "https://custom.example/py", ("UV_PYTHON_INSTALL_MIRROR",)),
        ("HF_ENDPOINT", "https://custom.example/hf", ("HF_ENDPOINT", "ROBODOJO_ASSET_TRANSPORT")),
        ("ROBODOJO_ASSET_TRANSPORT", "primary", ("ROBODOJO_ASSET_TRANSPORT",)),
        ("CONDARC", "/etc/custom-condarc.yaml", ("CONDARC", "MAMBARC")),
        ("MAMBARC", "/etc/custom-mambarc.yaml", ("CONDARC", "MAMBARC")),
        ("CONDA_CHANNELS", "conda-forge", ("CONDARC", "MAMBARC")),
    ],
)
def test_explicit_user_overrides_are_never_overwritten(tmp_path, env_var, value, blocked_keys):
    table = {
        **{url: ProbeResult(ok=False, error="timeout") for url in mirrors.UPSTREAM_PROBES.values()},
        "https://mirrors.cloud.tencent.com/pypi/simple/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://mirrors.nju.edu.cn/pytorch/whl/cpu/torch/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://registry.npmmirror.com/-/binary/python-build-standalone/": ProbeResult(
            ok=True, latency_s=0.04, status=200
        ),
        f"https://edgeone.gh-proxy.org/{mirrors._GITHUB_MIRROR_PROBE_PATH}": ProbeResult(
            ok=True, latency_s=0.04, status=200
        ),
        "https://hf-mirror.com/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://modelscope.cn/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.04, status=200
        ),
    }
    if env_var == "UV_PYTHON_INSTALL_MIRROR":
        benchmark = BenchmarkName.RLBENCH
    elif env_var == "ROBOSCOPE_PYTORCH_INDEX_BASE":
        benchmark = BenchmarkName.LIBERO
    else:
        benchmark = BenchmarkName.ROBODOJO
    selection = mirrors.configure_build_mirrors(
        benchmark, {env_var: value}, cache_dir=tmp_path / "mirrors", probe=_fake_probe(table)
    )
    for key in blocked_keys:
        assert key not in selection.env_updates


def test_libero_pro_files_url_override_skips_hf_mirror(tmp_path):
    table = {
        **{url: ProbeResult(ok=False, error="timeout") for url in mirrors.UPSTREAM_PROBES.values()},
        "https://mirrors.cloud.tencent.com/pypi/simple/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://hf-mirror.com/": ProbeResult(ok=True, latency_s=0.04, status=200),
        "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json": ProbeResult(
            ok=True, latency_s=0.04, status=200
        ),
    }
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.LIBERO_PRO,
        {"LIBERO_PRO_FILES_URL": "https://mirror.internal/libero-pro"},
        cache_dir=tmp_path / "mirrors",
        probe=_fake_probe(table),
    )
    assert "HF_ENDPOINT" not in selection.env_updates
    assert "PIP_INDEX_URL" in selection.env_updates


def test_selective_proxy_preserves_proxy_and_appends_no_proxy(tmp_path):
    recorded: list[tuple[str, dict[str, str]]] = []
    proxy_url = "http://100.72.64.19:12798"

    def probe(url: str, proxies: dict[str, str], timeout_s: float) -> ProbeResult:
        recorded.append((url, dict(proxies)))
        # Selective proxy tunnels huggingface.co quickly, does not accelerate pypi/github.
        if url == mirrors.UPSTREAM_PROBES["huggingface"]:
            assert proxies == {"http": proxy_url, "https": proxy_url}
            return ProbeResult(ok=True, latency_s=0.20, status=200)
        if url in (mirrors.UPSTREAM_PROBES["pypi"], mirrors.UPSTREAM_PROBES["python_standalone"]):
            assert proxies == {"http": proxy_url, "https": proxy_url}
            return ProbeResult(ok=False, error="proxy refused")
        # Domestic mirrors must always be probed directly (proxies={}).
        assert proxies == {}
        return ProbeResult(ok=True, latency_s=0.04, status=200)

    env = {
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "no_proxy": "localhost,127.0.0.1",
    }
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.METAWORLD, env, cache_dir=tmp_path / "mirrors", probe=probe
    )
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        assert key not in selection.env_updates
    assert selection.env_updates["PIP_INDEX_URL"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    assert selection.env_updates["UV_PYTHON_INSTALL_MIRROR"] == (
        "https://registry.npmmirror.com/-/binary/python-build-standalone"
    )
    no_proxy = selection.env_updates["no_proxy"].split(",")
    assert selection.env_updates["NO_PROXY"] == selection.env_updates["no_proxy"]
    assert no_proxy[:2] == ["localhost", "127.0.0.1"]
    assert "mirrors.cloud.tencent.com" in no_proxy
    assert "registry.npmmirror.com" in no_proxy
    assert "cdn.npmmirror.com" in no_proxy


def test_merge_no_proxy_deduplicates_and_respects_wildcard():
    assert mirrors.merge_no_proxy({"no_proxy": "*"}, ("hf-mirror.com",)) == {}
    merged = mirrors.merge_no_proxy(
        {"no_proxy": "localhost,hf-mirror.com", "NO_PROXY": "127.0.0.1,HF-MIRROR.COM"},
        ("hf-mirror.com", "mirrors.cloud.tencent.com"),
    )
    assert merged["no_proxy"] == "localhost,hf-mirror.com,127.0.0.1,mirrors.cloud.tencent.com"
    assert merged["NO_PROXY"] == merged["no_proxy"]


def test_socks_only_proxy_does_not_falsely_switch(tmp_path):
    called = []
    selection = mirrors.configure_build_mirrors(
        BenchmarkName.LIBERO,
        {"all_proxy": "socks5://127.0.0.1:1080"},
        cache_dir=tmp_path / "mirrors",
        probe=_fake_probe({}, called),
    )
    assert selection.env_updates == {}
    assert called == []


@pytest.mark.parametrize(
    "argv",
    [
        ("--no-mirror", "libero", "rt"),
        ("libero", "--no-mirror", "rt"),
        ("libero", "rt", "--no-mirror"),
    ],
)
def test_no_mirror_flag_may_stand_anywhere(argv):
    args = cli.build_parser().parse_args(["build", *argv])
    assert (args.benchmark, args.install_dir, args.no_mirror) == ("libero", Path("rt"), True)


def test_command_build_applies_mirrors_logs_once_and_honors_no_mirror(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROBOSCOPE_HOME", str(tmp_path / "rh"))
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))

    calls: list[dict[str, str]] = []
    probe_calls: list[BenchmarkName] = []

    def fake_configure(benchmark, env, *, cache_dir):
        probe_calls.append(benchmark)
        return mirrors.MirrorSelection(
            env_updates={"PIP_INDEX_URL": "https://mirrors.cloud.tencent.com/pypi/simple"},
            selected={"pypi": "mirrors.cloud.tencent.com"},
            no_proxy_hosts=("mirrors.cloud.tencent.com",),
        )

    def run(command, env, check):
        calls.append(dict(env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli, "configure_build_mirrors", fake_configure)

    # Default build runs mirror detection, injects env, and prints one transparent notice line.
    assert cli.command_build(
        cli.build_parser().parse_args(["build", "metaworld", str(tmp_path / "mw")]), run=run
    ) == cli.EXIT_OK
    assert probe_calls == [BenchmarkName.METAWORLD]
    assert calls[0]["PIP_INDEX_URL"] == "https://mirrors.cloud.tencent.com/pypi/simple"
    err_lines = [line for line in capsys.readouterr().err.splitlines() if "using mirrors" in line]
    assert len(err_lines) == 1
    assert "pypi=mirrors.cloud.tencent.com" in err_lines[0] and "--no-mirror" in err_lines[0]

    # --no-mirror skips mirror probing completely.
    assert cli.command_build(
        cli.build_parser().parse_args(["build", "metaworld", "--no-mirror", str(tmp_path / "mw2")]), run=run
    ) == cli.EXIT_OK
    assert len(probe_calls) == 1
    assert "PIP_INDEX_URL" not in calls[1]
    assert "using mirrors" not in capsys.readouterr().err


def test_git_instead_of_env_appends_and_respects_existing_github_rule():
    added = mirrors.git_instead_of_env(
        {"GIT_CONFIG_PARAMETERS": "'http.postBuffer=524288000'"},
        "https://edgeone.gh-proxy.org/",
    )
    assert added == {
        "GIT_CONFIG_PARAMETERS": (
            "'http.postBuffer=524288000' "
            "'url.https://edgeone.gh-proxy.org/https://github.com/.insteadOf=https://github.com/'"
        )
    }
    existing_params = mirrors.git_instead_of_env(
        {"GIT_CONFIG_PARAMETERS": "'url.https://my-mirror/https://github.com/.insteadOf=https://github.com/'"},
        "https://edgeone.gh-proxy.org/",
    )
    assert existing_params == {}
    existing_gh = mirrors.git_instead_of_env(
        {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "url.https://my-mirror/https://github.com/.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/",
        },
        "https://edgeone.gh-proxy.org/",
    )
    assert existing_gh == {}


def test_robocasa_asset_downloader_rewrites_hf_and_falls_back_from_box(monkeypatch):
    script = Path(__file__).resolve().parents[3] / "benchmarks/robocasa/build-robocasa-assets.py"
    spec = importlib.util.spec_from_file_location("build_robocasa_assets", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hf_url = "https://huggingface.co/datasets/nvidia/PhysicalAI-DigitalCousin-Assets/resolve/abc/lightwheel.zip"
    box_url = "https://utexas.box.com/shared/static/otdsyfjontk17jdp24bkhy2hgalofbh4.zip"
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert module.download_url_for(hf_url) == hf_url
    assert module.download_url_for(box_url) == box_url
    assert module.candidate_urls_for("textures.zip", box_url) == [
        box_url,
        f"{module._HF_BOX_FALLBACK_BASE}/textures.zip",
    ]
    assert module.candidate_urls_for("objaverse.zip", box_url) == [
        box_url,
        f"{module._HF_BOX_FALLBACK_BASE}/objaverse_v8.zip",
    ]

    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert module.download_url_for(hf_url) == (
        "https://hf-mirror.com/datasets/nvidia/PhysicalAI-DigitalCousin-Assets/resolve/abc/lightwheel.zip"
    )
    assert module.download_url_for(box_url) == box_url
    assert module.candidate_urls_for("textures.zip", box_url) == [
        "https://hf-mirror.com/datasets/gnrteehfffg/robocasa_assets/resolve/"
        "3dde32edadf14e2e53e8b8c8a41e0d90e01fedee/textures.zip",
        box_url,
    ]


def test_robocasa365_install_sources_rewrites_codeload_when_github_mirror_set(monkeypatch):
    script = Path(__file__).resolve().parents[3] / "benchmarks/robocasa365/install-sources.py"
    spec = importlib.util.spec_from_file_location("robocasa365_install_sources", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    codeload = "https://codeload.github.com/robocasa/robocasa/tar.gz/refs/tags/v1.0.1"
    monkeypatch.delenv("ROBOSCOPE_GITHUB_MIRROR", raising=False)
    assert module.candidate_source_urls({"url": codeload}) == [codeload]

    monkeypatch.setenv("ROBOSCOPE_GITHUB_MIRROR", "https://edgeone.gh-proxy.org/")
    assert module.candidate_source_urls({"url": codeload}) == [
        "https://edgeone.gh-proxy.org/https://github.com/robocasa/robocasa/archive/refs/tags/v1.0.1.tar.gz",
        codeload,
    ]


def test_robocasa365_asset_downloader_prefers_hf_mirror_when_set(monkeypatch):
    script = Path(__file__).resolve().parents[3] / "benchmarks/robocasa365/build-assets.py"
    spec = importlib.util.spec_from_file_location("robocasa365_build_assets", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    box_url = "https://utexas.box.com/shared/static/4i85ileasdvstmlln5sbvzptz7keuoy1.zip"
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert module.candidate_asset_urls("textures", box_url) == [
        box_url,
        module._HF_ARCHIVE_FALLBACKS["textures"],
    ]

    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert module.candidate_asset_urls("textures", box_url) == [
        "https://hf-mirror.com/datasets/robocasa/robocasa-assets/resolve/"
        "1b92c3d02ca4354984fec961357db0bff7b32166/textures.zip",
        box_url,
    ]

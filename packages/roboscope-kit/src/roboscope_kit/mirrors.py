# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Auto-detect slow or unreachable build endpoints and select verified download mirrors.

Used by ``roboscope build`` before invoking a benchmark's ``build-runtime.sh``. Every selected mirror is a
byte transport only: pinned commits, lock files, and SHA-256 checksums stay unchanged. Explicit user
environment variables and proxy settings are never overwritten.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from roboscope_kit.benchmark_specs import BenchmarkName

PROBE_TIMEOUT_S = 2.0
MIRROR_PROBE_TIMEOUT_S = 4.0
# Direct upstream latency at or below this threshold is treated as healthy without probing mirrors.
UPSTREAM_FAST_S = 0.5
# When upstream is reachable but slower than UPSTREAM_FAST_S, switch only if a mirror is clearly faster.
MIRROR_SPEEDUP_RATIO = 0.7
PROBE_USER_AGENT = "roboscope-kit"

_GITHUB_UPSTREAM_PROBE = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20250409/SHA256SUMS"
)
_GITHUB_MIRROR_PROBE_PATH = (
    "https://github.com/MINT-SJTU/RoboScope-Kit.git/info/refs?service=git-upload-pack"
)

_PROXY_ENV_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
_PYPI_OVERRIDE_VARS = (
    "PIP_INDEX_URL",
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_INDEX",
    "ROBOSCOPE_PYPI_INDEX_URL",
    "ROBOSCOPE_PYPI_INDEX",
)
_PYTORCH_OVERRIDE_VARS = ("ROBOSCOPE_PYTORCH_INDEX_BASE",)
_PYTHON_OVERRIDE_VARS = ("UV_PYTHON_INSTALL_MIRROR",)
_GITHUB_OVERRIDE_VARS = ("ROBOSCOPE_GITHUB_MIRROR",)
_HF_OVERRIDE_VARS = ("HF_ENDPOINT",)
_CONDA_OVERRIDE_VARS = ("CONDARC", "MAMBARC", "CONDA_CHANNELS")
_ROBODOJO_TRANSPORT_OVERRIDE_VARS = ("ROBODOJO_ASSET_TRANSPORT", "HF_ENDPOINT")


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of a single HTTP reachability and latency probe."""

    ok: bool
    latency_s: float | None = None
    status: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class MirrorEndpoint:
    """One verified mirror endpoint for a download channel."""

    name: str
    label: str
    url: str
    probe_url: str
    no_proxy_hosts: tuple[str, ...]


@dataclass(frozen=True)
class MirrorSelection:
    """Environment additions selected by startup endpoint probing."""

    env_updates: dict[str, str]
    selected: dict[str, str]
    no_proxy_hosts: tuple[str, ...]

    def format_notice(self, benchmark: BenchmarkName) -> str | None:
        if not self.selected:
            return None
        summary = ", ".join(f"{channel}={label}" for channel, label in self.selected.items())
        return (
            f"roboscope build {benchmark.value}: using mirrors ({summary}); "
            "pass --no-mirror or set mirror env vars to override"
        )


ProbeFn = Callable[[str, dict[str, str], float], ProbeResult]

UPSTREAM_PROBES: dict[str, str] = {
    # Probe actual package/wheel/release asset endpoints rather than lightweight HTML/git frontends:
    # frontends can answer under ~0.5s via edge cache even while wheel, tarball, or clone downloads stall.
    "pypi": "https://files.pythonhosted.org/packages/source/p/pip/pip-24.0.tar.gz",
    "pytorch": "https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp311-cp311-linux_x86_64.whl",
    "python_standalone": _GITHUB_UPSTREAM_PROBE,
    "github": _GITHUB_UPSTREAM_PROBE,
    "huggingface": "https://huggingface.co/",
    "conda": "https://conda.anaconda.org/conda-forge/noarch/repodata.json",
}

MIRROR_CANDIDATES: dict[str, tuple[MirrorEndpoint, ...]] = {
    "pypi": (
        MirrorEndpoint(
            name="tencent",
            label="mirrors.cloud.tencent.com",
            url="https://mirrors.cloud.tencent.com/pypi/simple",
            probe_url="https://mirrors.cloud.tencent.com/pypi/simple/",
            no_proxy_hosts=("mirrors.cloud.tencent.com",),
        ),
        MirrorEndpoint(
            name="tsinghua",
            label="pypi.tuna.tsinghua.edu.cn",
            url="https://pypi.tuna.tsinghua.edu.cn/simple",
            probe_url="https://pypi.tuna.tsinghua.edu.cn/simple/",
            no_proxy_hosts=("pypi.tuna.tsinghua.edu.cn",),
        ),
    ),
    "pytorch": (
        MirrorEndpoint(
            name="nju",
            label="mirrors.nju.edu.cn",
            url="https://mirrors.nju.edu.cn/pytorch/whl",
            probe_url="https://mirrors.nju.edu.cn/pytorch/whl/cpu/torch/",
            no_proxy_hosts=("mirrors.nju.edu.cn",),
        ),
        MirrorEndpoint(
            name="sjtu",
            label="mirror.sjtu.edu.cn",
            url="https://mirror.sjtu.edu.cn/pytorch-wheels",
            probe_url="https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/torch/",
            no_proxy_hosts=("mirror.sjtu.edu.cn",),
        ),
    ),
    "python_standalone": (
        MirrorEndpoint(
            name="npmmirror",
            label="registry.npmmirror.com",
            url="https://registry.npmmirror.com/-/binary/python-build-standalone",
            probe_url="https://registry.npmmirror.com/-/binary/python-build-standalone/",
            no_proxy_hosts=("registry.npmmirror.com", "cdn.npmmirror.com", "npmmirror.com"),
        ),
    ),
    "github": (
        MirrorEndpoint(
            name="edgeone-gh-proxy",
            label="edgeone.gh-proxy.org",
            url="https://edgeone.gh-proxy.org",
            probe_url=f"https://edgeone.gh-proxy.org/{_GITHUB_MIRROR_PROBE_PATH}",
            no_proxy_hosts=("edgeone.gh-proxy.org",),
        ),
        MirrorEndpoint(
            name="hk-gh-proxy",
            label="hk.gh-proxy.org",
            url="https://hk.gh-proxy.org",
            probe_url=f"https://hk.gh-proxy.org/{_GITHUB_MIRROR_PROBE_PATH}",
            no_proxy_hosts=("hk.gh-proxy.org",),
        ),
        MirrorEndpoint(
            name="cdn-gh-proxy",
            label="cdn.gh-proxy.org",
            url="https://cdn.gh-proxy.org",
            probe_url=f"https://cdn.gh-proxy.org/{_GITHUB_MIRROR_PROBE_PATH}",
            no_proxy_hosts=("cdn.gh-proxy.org",),
        ),
        MirrorEndpoint(
            name="gh-proxy-org",
            label="gh-proxy.org",
            url="https://gh-proxy.org",
            probe_url=f"https://gh-proxy.org/{_GITHUB_MIRROR_PROBE_PATH}",
            no_proxy_hosts=("gh-proxy.org",),
        ),
        MirrorEndpoint(
            name="gh-proxy-com",
            label="gh-proxy.com",
            url="https://gh-proxy.com",
            probe_url=f"https://gh-proxy.com/{_GITHUB_MIRROR_PROBE_PATH}",
            no_proxy_hosts=("gh-proxy.com",),
        ),
    ),
    "huggingface": (
        MirrorEndpoint(
            name="hf-mirror",
            label="hf-mirror.com",
            url="https://hf-mirror.com",
            probe_url="https://hf-mirror.com/",
            no_proxy_hosts=("hf-mirror.com",),
        ),
    ),
    "robodojo_assets": (
        MirrorEndpoint(
            name="modelscope",
            label="modelscope.cn",
            url="https://modelscope.cn",
            probe_url="https://modelscope.cn/",
            no_proxy_hosts=("modelscope.cn",),
        ),
    ),
    "conda": (
        MirrorEndpoint(
            name="tsinghua",
            label="mirrors.tuna.tsinghua.edu.cn",
            url="https://mirrors.tuna.tsinghua.edu.cn/anaconda",
            probe_url="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json",
            no_proxy_hosts=("mirrors.tuna.tsinghua.edu.cn",),
        ),
        MirrorEndpoint(
            name="ustc",
            label="mirrors.ustc.edu.cn",
            url="https://mirrors.ustc.edu.cn/anaconda",
            probe_url="https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json",
            no_proxy_hosts=("mirrors.ustc.edu.cn",),
        ),
    ),
}

# Which download channels each buildable benchmark's build-runtime.sh uses.
BENCHMARK_MIRROR_CHANNELS: dict[BenchmarkName, tuple[str, ...]] = {
    BenchmarkName.CALVIN: ("pypi", "pytorch", "python_standalone", "github"),
    BenchmarkName.LIBERO: ("pypi", "pytorch", "conda", "github"),
    BenchmarkName.LIBERO_PLUS: ("pypi", "pytorch", "conda", "github", "huggingface"),
    BenchmarkName.LIBERO_PRO: ("pypi", "pytorch", "conda", "github", "huggingface"),
    BenchmarkName.MANISKILL: ("pypi", "python_standalone", "github"),
    BenchmarkName.METAWORLD: ("pypi", "python_standalone"),
    BenchmarkName.RLBENCH: ("pypi", "python_standalone", "conda", "github", "huggingface"),
    BenchmarkName.ROBOCASA: ("pypi", "conda", "github", "huggingface"),
    BenchmarkName.ROBOCASA365: ("pypi", "pytorch", "python_standalone", "github", "huggingface"),
    BenchmarkName.ROBODOJO: ("pypi", "conda", "github", "huggingface", "robodojo_assets"),
    BenchmarkName.ROBOINF: ("pypi", "github", "huggingface"),
    BenchmarkName.ROBOMIMIC: ("pypi", "python_standalone", "github"),
    BenchmarkName.ROBOTWIN: ("pypi", "pytorch", "conda", "github", "huggingface"),
    BenchmarkName.SIMPLER_ENV: ("pypi", "python_standalone", "github"),
}


def _nonempty(env: Mapping[str, str], names: Sequence[str]) -> bool:
    return any(bool(env.get(name, "").strip()) for name in names)


def _split_no_proxy(env: Mapping[str, str]) -> list[str]:
    entries: list[str] = []
    seen: set[str] = set()
    for key in ("no_proxy", "NO_PROXY"):
        raw = env.get(key, "")
        for token in raw.split(","):
            item = token.strip()
            if item and item.lower() not in seen:
                entries.append(item)
                seen.add(item.lower())
    return entries


def _host_bypasses_proxy(host: str, no_proxy_entries: Sequence[str]) -> bool:
    target = host.lower().strip(".")
    for entry in no_proxy_entries:
        candidate = entry.lower().strip()
        if candidate == "*":
            return True
        if ":" in candidate and not candidate.startswith("["):
            candidate = candidate.rsplit(":", 1)[0]
        candidate = candidate.lstrip(".")
        if candidate and (target == candidate or target.endswith(f".{candidate}")):
            return True
    return False


def _extract_proxy_settings(env: Mapping[str, str]) -> tuple[dict[str, str], bool, bool]:
    """Return ``(urllib_proxies, has_any_proxy, socks_only)`` from ``env``."""

    proxies: dict[str, str] = {}
    for scheme, keys in (("http", ("http_proxy", "HTTP_PROXY")), ("https", ("https_proxy", "HTTPS_PROXY"))):
        for key in keys:
            value = env.get(key, "").strip()
            if value:
                proxies[scheme] = value
                break
    all_proxy = (env.get("all_proxy") or env.get("ALL_PROXY") or "").strip()
    has_any = bool(proxies) or bool(all_proxy)
    if not proxies and all_proxy:
        scheme = urllib.parse.urlsplit(all_proxy).scheme.lower()
        if scheme in ("http", "https"):
            proxies = {"http": all_proxy, "https": all_proxy}
        else:
            return {}, True, True
    return proxies, has_any, False


def _proxies_for_url(url: str, env: Mapping[str, str], base_proxies: dict[str, str]) -> dict[str, str]:
    if not base_proxies:
        return {}
    host = urllib.parse.urlsplit(url).hostname or ""
    if host and _host_bypasses_proxy(host, _split_no_proxy(env)):
        return {}
    return base_proxies


def merge_no_proxy(env: Mapping[str, str], hosts: Sequence[str]) -> dict[str, str]:
    """Append ``hosts`` to ``no_proxy`` and ``NO_PROXY`` while preserving existing entries."""

    if not hosts:
        return {}
    existing = _split_no_proxy(env)
    if "*" in existing:
        return {}
    seen = {item.lower() for item in existing}
    merged = list(existing)
    for host in hosts:
        clean = host.strip()
        if clean and clean.lower() not in seen:
            merged.append(clean)
            seen.add(clean.lower())
    value = ",".join(merged)
    return {"no_proxy": value, "NO_PROXY": value}


def git_instead_of_env(env: Mapping[str, str], mirror_base: str) -> dict[str, str]:
    """Return ``GIT_CONFIG_PARAMETERS`` rewriting ``https://github.com/`` via ``mirror_base``.

    Uses ``GIT_CONFIG_PARAMETERS`` (supported since Git 1.7.7, including Ubuntu 20.04's Git 2.25)
    instead of ``GIT_CONFIG_COUNT`` (Git 2.31+), preserves any existing entries, and skips if the
    user already configured an ``insteadOf`` rule targeting ``github.com``.
    """

    existing_params = env.get("GIT_CONFIG_PARAMETERS", "").strip()
    lowered_params = existing_params.lower()
    if "insteadof" in lowered_params and "github.com" in lowered_params:
        return {}
    try:
        count = int(env.get("GIT_CONFIG_COUNT", "0").strip() or "0")
    except ValueError:
        count = 0
    for idx in range(max(0, count)):
        key = env.get(f"GIT_CONFIG_KEY_{idx}", "").strip().lower()
        value = env.get(f"GIT_CONFIG_VALUE_{idx}", "").strip().lower()
        if key.startswith("url.") and key.endswith(".insteadof") and "github.com" in value:
            return {}
    base = mirror_base.rstrip("/")
    entry = f"'url.{base}/https://github.com/.insteadOf=https://github.com/'"
    combined = f"{existing_params} {entry}" if existing_params else entry
    return {"GIT_CONFIG_PARAMETERS": combined}


def probe_http(url: str, proxies: dict[str, str], timeout_s: float = PROBE_TIMEOUT_S) -> ProbeResult:
    """Measure HTTPS reachability and HEAD/GET latency for ``url`` using ``proxies``."""

    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    # Git smart-HTTP info/refs endpoints require GET rather than HEAD and must return an actual
    # git-upload-pack advertisement (so parked/HTML redirect pages cannot pass as working mirrors).
    is_git_probe = "info/refs?service=" in url
    method = "GET" if is_git_probe else "HEAD"
    request = urllib.request.Request(url, method=method, headers={"User-Agent": PROBE_USER_AGENT})
    started = time.monotonic()
    try:
        with opener.open(request, timeout=timeout_s) as response:
            status = int(getattr(response, "status", 200))
            if is_git_probe:
                content_type = str(response.headers.get("Content-Type", "")).lower()
                body = response.read(256)
                if "git-upload-pack" not in content_type and b"service=git-upload-pack" not in body:
                    return ProbeResult(
                        ok=False,
                        latency_s=time.monotonic() - started,
                        status=status,
                        error="non-git smart-http response",
                    )
            return ProbeResult(ok=status < 400, latency_s=time.monotonic() - started, status=status)
    except urllib.error.HTTPError as exc:
        return ProbeResult(
            ok=False,
            latency_s=time.monotonic() - started,
            status=int(exc.code),
            error=f"HTTP {exc.code}",
        )
    except (OSError, ValueError) as exc:
        return ProbeResult(ok=False, latency_s=time.monotonic() - started, error=str(exc))


def render_condarc(mirror: MirrorEndpoint) -> str:
    """Render an isolated condarc mapping ``conda-forge`` and ``defaults`` to ``mirror``."""

    base = mirror.url.rstrip("/")
    return (
        "# Generated by roboscope build for domestic conda mirror transport.\n"
        "custom_channels:\n"
        f"  conda-forge: {base}/cloud\n"
        "default_channels:\n"
        f"  - {base}/pkgs/main\n"
        f"  - {base}/pkgs/r\n"
        f"  - {base}/pkgs/msys2\n"
        "channel_priority: strict\n"
        "show_channel_urls: true\n"
    )


def write_condarc(cache_dir: Path, mirror: MirrorEndpoint) -> Path:
    """Write ``condarc-<mirror>.yaml`` atomically inside ``cache_dir`` and return its path."""

    text = render_condarc(mirror)
    path = cache_dir / f"condarc-{mirror.name}.yaml"
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        cache_dir.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.{os.getpid()}")
        staging.write_text(text, encoding="utf-8")
        os.replace(staging, path)
    return path


def _channel_overridden(benchmark: BenchmarkName, channel: str, env: Mapping[str, str]) -> bool:
    if channel == "pypi":
        return _nonempty(env, _PYPI_OVERRIDE_VARS)
    if channel == "pytorch":
        return _nonempty(env, _PYTORCH_OVERRIDE_VARS)
    if channel == "python_standalone":
        return _nonempty(env, _PYTHON_OVERRIDE_VARS)
    if channel == "github":
        return _nonempty(env, _GITHUB_OVERRIDE_VARS)
    if channel == "huggingface":
        if benchmark is BenchmarkName.LIBERO_PRO and _nonempty(env, ("LIBERO_PRO_FILES_URL",)):
            return True
        return _nonempty(env, _HF_OVERRIDE_VARS)
    if channel == "robodojo_assets":
        return _nonempty(env, _ROBODOJO_TRANSPORT_OVERRIDE_VARS)
    if channel == "conda":
        return _nonempty(env, _CONDA_OVERRIDE_VARS)
    return False


def _should_switch(upstream: ProbeResult, mirror: ProbeResult, *, fast_s: float) -> bool:
    if not mirror.ok or mirror.latency_s is None:
        return False
    if not upstream.ok or upstream.latency_s is None:
        return True
    if upstream.latency_s <= fast_s:
        return False
    return mirror.latency_s < upstream.latency_s * MIRROR_SPEEDUP_RATIO


def _pick_fastest_mirror(
    upstream: ProbeResult,
    results: Sequence[tuple[MirrorEndpoint, ProbeResult]],
    *,
    fast_s: float,
) -> MirrorEndpoint | None:
    viable = [
        (result.latency_s, index, endpoint)
        for index, (endpoint, result) in enumerate(results)
        if _should_switch(upstream, result, fast_s=fast_s) and result.latency_s is not None
    ]
    if not viable:
        return None
    viable.sort(key=lambda item: (item[0], item[1]))
    return viable[0][2]


def configure_build_mirrors(
    benchmark: BenchmarkName,
    env: Mapping[str, str],
    *,
    cache_dir: Path,
    probe: ProbeFn = probe_http,
    timeout_s: float = PROBE_TIMEOUT_S,
    fast_s: float = UPSTREAM_FAST_S,
) -> MirrorSelection:
    """Probe required upstream endpoints for ``benchmark`` and return mirror env updates.

    Explicit user overrides and proxy variables are never overwritten. When a mirror is chosen and
    a proxy is active in ``env``, the mirror hostnames are added to ``no_proxy`` / ``NO_PROXY`` so
    selective proxies (such as AutoDL ``network_turbo``) do not break direct domestic downloads.
    """

    channels = BENCHMARK_MIRROR_CHANNELS.get(benchmark, ())
    if not channels:
        return MirrorSelection({}, {}, ())

    base_proxies, has_any_proxy, socks_only = _extract_proxy_settings(env)
    if socks_only:
        return MirrorSelection({}, {}, ())

    active_channels = [ch for ch in channels if not _channel_overridden(benchmark, ch, env)]
    if not active_channels:
        return MirrorSelection({}, {}, ())

    # Map channels to the upstream endpoint they test (robodojo_assets shares huggingface upstream).
    upstream_keys: list[str] = []
    for channel in active_channels:
        key = "huggingface" if channel == "robodojo_assets" else channel
        if key in UPSTREAM_PROBES and key not in upstream_keys:
            upstream_keys.append(key)

    upstream_results: dict[str, ProbeResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(upstream_keys))) as pool:
        futures = {
            key: pool.submit(
                probe,
                UPSTREAM_PROBES[key],
                _proxies_for_url(UPSTREAM_PROBES[key], env, base_proxies),
                timeout_s,
            )
            for key in upstream_keys
        }
        for key, future in futures.items():
            upstream_results[key] = future.result()

    # Probe domestic mirrors directly (bypassing any selective proxy) only for channels whose
    # upstream failed or exceeded the fast threshold.
    degraded_channels = [
        ch
        for ch in active_channels
        if (
            not (res := upstream_results["huggingface" if ch == "robodojo_assets" else ch]).ok
            or res.latency_s is None
            or res.latency_s > fast_s
        )
    ]
    if not degraded_channels:
        return MirrorSelection({}, {}, ())

    mirror_probes: dict[str, list[tuple[MirrorEndpoint, ProbeResult]]] = {ch: [] for ch in degraded_channels}
    probe_jobs = [
        (channel, endpoint)
        for channel in degraded_channels
        for endpoint in MIRROR_CANDIDATES.get(channel, ())
    ]
    mirror_timeout_s = max(timeout_s, MIRROR_PROBE_TIMEOUT_S)
    with ThreadPoolExecutor(max_workers=max(1, len(probe_jobs))) as pool:
        mirror_futures = [
            (channel, endpoint, pool.submit(probe, endpoint.probe_url, {}, mirror_timeout_s))
            for channel, endpoint in probe_jobs
        ]
        for channel, endpoint, future in mirror_futures:
            mirror_probes[channel].append((endpoint, future.result()))

    env_updates: dict[str, str] = {}
    selected: dict[str, str] = {}
    no_proxy_hosts: list[str] = []

    for channel in degraded_channels:
        upstream_key = "huggingface" if channel == "robodojo_assets" else channel
        chosen = _pick_fastest_mirror(upstream_results[upstream_key], mirror_probes[channel], fast_s=fast_s)
        if chosen is None:
            continue
        no_proxy_hosts.extend(chosen.no_proxy_hosts)
        if channel == "pypi":
            env_updates["PIP_INDEX_URL"] = chosen.url
            env_updates["UV_DEFAULT_INDEX"] = chosen.url
            env_updates["UV_INDEX_URL"] = chosen.url
            selected["pypi"] = chosen.label
        elif channel == "pytorch":
            env_updates["ROBOSCOPE_PYTORCH_INDEX_BASE"] = chosen.url
            selected["pytorch"] = chosen.label
        elif channel == "python_standalone":
            env_updates["UV_PYTHON_INSTALL_MIRROR"] = chosen.url
            selected["python"] = chosen.label
        elif channel == "github":
            env_updates["ROBOSCOPE_GITHUB_MIRROR"] = chosen.url
            env_updates.update(git_instead_of_env(env, chosen.url))
            selected["github"] = chosen.label
        elif channel == "huggingface":
            env_updates["HF_ENDPOINT"] = chosen.url
            selected["hf"] = chosen.label
        elif channel == "robodojo_assets":
            env_updates["ROBODOJO_ASSET_TRANSPORT"] = "modelscope"
            selected["assets"] = chosen.label
        elif channel == "conda":
            condarc_path = write_condarc(cache_dir, chosen)
            env_updates["CONDARC"] = str(condarc_path)
            env_updates["MAMBARC"] = str(condarc_path)
            selected["conda"] = chosen.label

    deduped_hosts = tuple(dict.fromkeys(no_proxy_hosts))
    if deduped_hosts and has_any_proxy:
        env_updates.update(merge_no_proxy(env, deduped_hosts))

    return MirrorSelection(env_updates=env_updates, selected=selected, no_proxy_hosts=deduped_hosts)


__all__ = [
    "BENCHMARK_MIRROR_CHANNELS",
    "MIRROR_CANDIDATES",
    "MIRROR_PROBE_TIMEOUT_S",
    "MIRROR_SPEEDUP_RATIO",
    "PROBE_TIMEOUT_S",
    "UPSTREAM_FAST_S",
    "UPSTREAM_PROBES",
    "MirrorEndpoint",
    "MirrorSelection",
    "ProbeResult",
    "configure_build_mirrors",
    "git_instead_of_env",
    "merge_no_proxy",
    "probe_http",
    "render_condarc",
    "write_condarc",
]

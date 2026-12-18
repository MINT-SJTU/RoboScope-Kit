"""Generate a circular-avatar contributors image from the GitHub API."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

API_BASE = "https://api.github.com"
USER_AGENT = "roboscope-kit-contributors-generator"
DEFAULT_COLUMNS = 12
DEFAULT_AVATAR_SIZE = 64
DEFAULT_GAP = 4
DEFAULT_SCALE = 2
BORDER_RGBA = (192, 192, 192, 220)
FETCH_ATTEMPTS = 3


def _github_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _fetch_bytes(url: str, headers: dict[str, str]) -> tuple[bytes, dict[str, str]]:
    last_error: Exception | None = None
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read(), dict(response.headers.items())
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < FETCH_ATTEMPTS:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def _parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        pieces = [piece.strip() for piece in part.split(";")]
        if len(pieces) < 2:
            continue
        if 'rel="next"' in pieces[1:] and pieces[0].startswith("<") and pieces[0].endswith(">"):
            return pieces[0][1:-1]
    return None


def fetch_contributors(repo: str, token: str | None, max_count: int) -> list[dict[str, Any]]:
    contributors: list[dict[str, Any]] = []
    url: str | None = f"{API_BASE}/repos/{repo}/contributors?per_page=100"
    headers = _github_headers(token)

    while url and len(contributors) < max_count:
        raw, response_headers = _fetch_bytes(url, headers)
        page = json.loads(raw)
        next_url = _parse_next_link(response_headers.get("Link") or response_headers.get("link"))
        if not isinstance(page, list) or not page:
            break
        for entry in page:
            login = entry.get("login", "")
            if entry.get("type") == "Bot" or login.endswith("[bot]"):
                continue
            if not entry.get("avatar_url"):
                continue
            contributors.append(entry)
            if len(contributors) >= max_count:
                break
        url = next_url

    return contributors


def _avatar_fetch_url(avatar_url: str, size_px: int) -> str:
    parsed = urllib.parse.urlsplit(avatar_url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    filtered = [(k, v) for k, v in query if k not in {"s", "size"}]
    filtered.append(("s", str(size_px)))
    return urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(filtered)))


def _download_avatar(entry: dict[str, Any], size_px: int) -> Image.Image:
    url = _avatar_fetch_url(entry["avatar_url"], size_px)
    raw, _ = _fetch_bytes(url, {"User-Agent": USER_AGENT})
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGBA").resize((size_px, size_px), Image.Resampling.LANCZOS)


def _circle_mask_and_ring(diameter: int, border_px: int) -> tuple[Image.Image, Image.Image]:
    ss = 4
    big = diameter * ss
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, big - 1, big - 1), fill=255)
    mask = mask.resize((diameter, diameter), Image.Resampling.LANCZOS)

    ring = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    if border_px > 0:
        ImageDraw.Draw(ring).ellipse(
            (0, 0, big - 1, big - 1),
            outline=BORDER_RGBA,
            width=border_px * ss,
        )
    ring = ring.resize((diameter, diameter), Image.Resampling.LANCZOS)
    return mask, ring


def render_grid(
    avatars: list[Image.Image],
    *,
    columns: int,
    avatar_size: int,
    gap: int,
    scale: int,
) -> Image.Image:
    if not avatars:
        raise ValueError("no contributors found to render")

    cols = min(len(avatars), columns)
    rows = math.ceil(len(avatars) / columns)
    cell = avatar_size * scale
    step_gap = gap * scale
    width = cols * cell + (cols - 1) * step_gap
    height = rows * cell + (rows - 1) * step_gap

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    mask, ring = _circle_mask_and_ring(cell, border_px=scale)

    for index, avatar in enumerate(avatars):
        row, col = divmod(index, columns)
        x = col * (cell + step_gap)
        y = row * (cell + step_gap)
        tile = Image.new("RGBA", (cell, cell), (0, 0, 0, 0))
        tile.paste(avatar, (0, 0), mask)
        tile = Image.alpha_composite(tile, ring)
        canvas.alpha_composite(tile, (x, y))

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="GitHub repository in owner/name form")
    parser.add_argument("--output", required=True, type=Path, help="Output image path (.webp or .png)")
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--avatar-size", type=int, default=DEFAULT_AVATAR_SIZE)
    parser.add_argument("--gap", type=int, default=DEFAULT_GAP)
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE)
    parser.add_argument("--max", dest="max_count", type=int, default=100)
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    contributors = fetch_contributors(args.repo, token, args.max_count)
    pixel_size = args.avatar_size * args.scale

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        avatars = list(pool.map(lambda entry: _download_avatar(entry, pixel_size), contributors))

    image = render_grid(
        avatars,
        columns=args.columns,
        avatar_size=args.avatar_size,
        gap=args.gap,
        scale=args.scale,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".webp":
        image.save(args.output, format="WEBP", quality=88, method=6)
    else:
        image.save(args.output, format="PNG", optimize=True)

    print(
        f"Rendered {len(contributors)} contributors ({image.width}x{image.height}) "
        f"to {args.output} ({args.output.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()

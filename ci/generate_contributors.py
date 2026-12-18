"""Generate a circular-avatar contributors image from GitHub commit history."""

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

GRAPHQL_URL = "https://api.github.com/graphql"
USER_AGENT = "roboscope-kit-contributors-generator"
DEFAULT_COLUMNS = 12
DEFAULT_AVATAR_SIZE = 64
DEFAULT_GAP = 4
DEFAULT_SCALE = 2
BORDER_RGBA = (192, 192, 192, 220)
FETCH_ATTEMPTS = 3

HISTORY_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      target {
        ... on Commit {
          history(first: 100, after: $cursor) {
            pageInfo {
              hasNextPage
              endCursor
            }
            nodes {
              authors(first: 20) {
                nodes {
                  user {
                    login
                    databaseId
                    avatarUrl
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
"""


def _fetch_bytes(
    url: str,
    headers: dict[str, str],
    *,
    data: bytes | None = None,
) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < FETCH_ATTEMPTS:
                time.sleep(attempt)
    assert last_error is not None
    raise last_error


def fetch_contributors(repo: str, token: str | None, max_count: int) -> list[dict[str, Any]]:
    if not token:
        raise RuntimeError("GITHUB_TOKEN or GH_TOKEN is required to query the GitHub GraphQL API")
    owner, sep, name = repo.partition("/")
    if not sep or not owner or not name:
        raise ValueError(f"invalid repository name: {repo!r} (expected owner/name)")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }

    counts: dict[str, int] = {}
    users: dict[str, dict[str, Any]] = {}
    cursor: str | None = None

    while True:
        payload = json.dumps(
            {
                "query": HISTORY_QUERY,
                "variables": {"owner": owner, "name": name, "cursor": cursor},
            }
        ).encode("utf-8")
        response = json.loads(_fetch_bytes(GRAPHQL_URL, headers, data=payload))
        if response.get("errors"):
            raise RuntimeError(f"GitHub GraphQL error: {response['errors']}")

        repo_data = response.get("data", {}).get("repository")
        if not repo_data or not repo_data.get("defaultBranchRef"):
            raise RuntimeError(f"could not read default branch history for {repo}")

        history = repo_data["defaultBranchRef"]["target"]["history"]
        for commit in history["nodes"]:
            seen_in_commit: set[str] = set()
            for actor in commit["authors"]["nodes"]:
                user = actor.get("user")
                if not user:
                    continue
                login = user.get("login", "")
                avatar_url = user.get("avatarUrl", "")
                if not login or not avatar_url or login.endswith("[bot]"):
                    continue
                if login in seen_in_commit:
                    continue
                seen_in_commit.add(login)
                counts[login] = counts.get(login, 0) + 1
                users[login] = {
                    "login": login,
                    "database_id": user.get("databaseId") or 0,
                    "avatar_url": avatar_url,
                }

        page_info = history["pageInfo"]
        if not page_info["hasNextPage"]:
            break
        cursor = page_info["endCursor"]

    ordered = sorted(
        users.values(),
        key=lambda entry: (-counts[entry["login"]], entry["database_id"]),
    )
    return ordered[:max_count]


def _avatar_fetch_url(avatar_url: str, size_px: int) -> str:
    parsed = urllib.parse.urlsplit(avatar_url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    filtered = [(k, v) for k, v in query if k not in {"s", "size"}]
    filtered.append(("s", str(size_px)))
    return urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(filtered)))


def _download_avatar(entry: dict[str, Any], size_px: int) -> Image.Image:
    url = _avatar_fetch_url(entry["avatar_url"], size_px)
    raw = _fetch_bytes(url, {"User-Agent": USER_AGENT})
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

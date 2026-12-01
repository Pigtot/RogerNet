# ------------------------------------------------------------
# youtube.py — fetch a YouTube video with yt-dlp, ONLY with a permission basis.
#
# "Publicly watchable" is not the same as "allowed to download".
# This module therefore refuses unless one of these is true:
#   * YouTube itself reports a Creative Commons licence for the video, or
#   * the user states it is their OWN upload (permission="own-upload";
#     for those, YouTube Studio / Google Takeout export is the official route).
# It never uses cookies, logins, or any paywall/DRM bypass, and caps
# resolution and file size. Metadata (licence, uploader, URL) is saved
# next to the video so provenance is never lost.
# ------------------------------------------------------------

from __future__ import annotations

import json
from pathlib import Path

from rogernet.acquisition import budget, inventory
from rogernet.config import project_root, settings

ALLOWED_PERMISSIONS = {"creative-commons", "own-upload"}


def permission_ok(info: dict, permission: str) -> tuple[bool, str]:
    """Decide whether downloading is permitted. Returns (ok, reason)."""
    if permission not in ALLOWED_PERMISSIONS:
        return False, f"unknown permission basis {permission!r}"
    lic = (info.get("license") or "").strip()
    if permission == "creative-commons":
        if "creative commons" in lic.lower():
            return True, f"YouTube reports licence: {lic}"
        return False, f"YouTube licence is {lic or 'standard (not Creative Commons)'}; refusing"
    return True, "user states this is their own upload"


def _ydl_opts(out_dir: Path, max_h: int, max_mb: int) -> dict:
    return {
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        # best MP4 video <= max_h plus m4a audio, merged by ffmpeg; else best single file <= max_h
        "format": f"bv*[height<={max_h}][ext=mp4]+ba[ext=m4a]/b[height<={max_h}][ext=mp4]/b[height<={max_h}]",
        "merge_output_format": "mp4",
        "max_filesize": max_mb * 1024 * 1024,
        "noplaylist": True,
        "retries": settings()["acquisition"]["max_retries"],
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }


def inspect(url: str) -> dict:
    """Metadata only — nothing is downloaded."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True, "skip_download": True}) as ydl:
        return ydl.extract_info(url, download=False)


def estimate_bytes(info: dict, max_h: int) -> int:
    """Rough size of the chosen formats (yt-dlp gives filesize or filesize_approx)."""
    best_v = best_a = 0
    for f in info.get("formats") or []:
        size = f.get("filesize") or f.get("filesize_approx") or 0
        if f.get("vcodec") not in (None, "none") and (f.get("height") or 0) <= max_h and f.get("ext") == "mp4":
            best_v = max(best_v, size)
        if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none") and f.get("ext") == "m4a":
            best_a = max(best_a, size)
    return best_v + best_a


def fetch(url: str, permission: str, *, budget_gb: float | None = None,
          dry_run: bool = False, max_filesize_mb: int | None = None) -> Path | None:
    import yt_dlp

    cfg = settings()["acquisition"]["youtube"]
    info = inspect(url)
    ok, reason = permission_ok(info, permission)
    est = estimate_bytes(info, cfg["max_height"])
    print(f"[youtube] {info.get('title')!r} by {info.get('uploader')} "
          f"({info.get('duration')} s) ~{est / 1e6:.1f} MB")
    print(f"  permission: {reason}")
    if not ok:
        raise PermissionError(reason)
    chk = budget.check(est, budget_gb)
    print("  " + chk.describe())
    if not chk.ok:
        raise RuntimeError("Over budget.")
    if dry_run:
        return None

    out_dir = project_root() / settings()["paths"]["data_root"] / "raw" / "youtube" / info["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_mb = max_filesize_mb or cfg["max_filesize_mb"]
    with yt_dlp.YoutubeDL(_ydl_opts(out_dir, cfg["max_height"], cap_mb)) as ydl:
        ydl.download([url])
    video = next(out_dir.glob(f"{info['id']}.mp4"), None)
    if video is None:  # yt-dlp skips (without error) files above max_filesize
        raise RuntimeError(f"no video written for {info['id']}: probably larger than the {cap_mb} MB "
                           "per-file cap (use --max-filesize-mb to raise it for this call)")
    keep = {k: info.get(k) for k in (
        "id", "title", "uploader", "uploader_id", "channel_url", "webpage_url", "license",
        "upload_date", "duration", "width", "height", "fps", "description")}
    keep["permission_basis"] = reason
    keep["downloaded_with"] = f"yt-dlp {yt_dlp.version.__version__}"
    meta = out_dir / "source_info.json"
    meta.write_text(json.dumps(keep, indent=1))

    inv = inventory.load()
    for p in (video, meta):
        inventory.record_file(
            inv, p, source_id="youtube", url=info.get("webpage_url"), revision=None,
            extra={"license": info.get("license"), "permission_basis": reason, "transferred": True},
        )
    inventory.save(inv)
    print(f"  ok: {video.relative_to(project_root())}")
    return video

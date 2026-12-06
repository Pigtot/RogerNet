# Verify the local public Mac archive and stage the files a publisher needs for review.
import argparse
import hashlib
import json
import plistlib
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "macos/RogerNet/store"
MODELS = {"LongForecast", "GRUForecast", "PINNForecast", "HalfSecondForecast", "PlayerPoseForecast"}
SANDBOX = {
    "com.apple.security.app-sandbox": True,
    "com.apple.security.files.user-selected.read-write": True,
    "com.apple.security.files.bookmarks.app-scope": True,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_slice(grants, details, bundle):
    """Separate signing identifiers from permissions and report what codesign actually saw."""
    lines = details.splitlines()
    require(
        any("runtime" in line and "flags=" in line for line in lines), "Hardened runtime missing."
    )
    signed_team = next(
        (s.removeprefix("TeamIdentifier=") for s in lines if s.startswith("TeamIdentifier=")), ""
    )
    team = None if signed_team in {"", "not set"} else signed_team
    signature = (
        "local/ad hoc"
        if "Signature=adhoc" in lines
        else next(
            (s.removeprefix("Authority=") for s in lines if s.startswith("Authority=")),
            "unidentified signer",
        )
    )
    require(
        signature != "local/ad hoc" or team is None, "Ad hoc signature unexpectedly reports a team."
    )
    permissions = dict(grants)
    if (value := permissions.pop("com.apple.developer.team-identifier", None)) is not None:
        require(bool(team) and value == team, "Team entitlement does not match the signature.")
    if (value := permissions.pop("com.apple.application-identifier", None)) is not None:
        # Older App ID prefixes can differ from the signing team. Check the exact bundle suffix.
        require(
            bool(team)
            and isinstance(value, str)
            and re.fullmatch(r"[A-Z0-9]{10}\." + re.escape(bundle), value) is not None,
            "Unexpected signed application identifier.",
        )
    if "com.apple.security.get-task-allow" in permissions:
        require(
            permissions.pop("com.apple.security.get-task-allow") is False, "Debugging is enabled."
        )
    require(
        permissions == SANDBOX and all(v is True for v in permissions.values()),
        "Unexpected public archive permissions.",
    )
    return signature, team


def stage(archive, screenshot, fixture, out):
    app = archive / "Products/Applications/RogerNet.app"
    contents = app / "Contents"
    binary = contents / "MacOS/RogerNet"
    resources = contents / "Resources"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    require(info["CFBundleIdentifier"] == "org.rogernet.studio", "Expected the public app.")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    architectures = subprocess.check_output(["lipo", "-archs", binary], text=True).split()
    require(set(architectures) == {"arm64", "x86_64"}, "Expected a universal Mac build.")
    slices = []
    for arch in architectures:
        grants = subprocess.check_output(
            ["codesign", "-d", "--arch", arch, "--entitlements", "-", "--xml", app]
        )
        details = subprocess.run(
            ["codesign", "-dvvv", "--arch", arch, app], capture_output=True, text=True, check=True
        )
        slices.append(
            check_slice(plistlib.loads(grants), details.stderr, info["CFBundleIdentifier"])
        )
    require(len(set(slices)) == 1, "Archive slices have different signers.")
    signer, team = slices[0]
    archive_team = (
        plistlib.loads((archive / "Info.plist").read_bytes())["ApplicationProperties"].get("Team")
        or None
    )
    require(archive_team == team, "Archive metadata and signed app disagree about the team.")
    expected = {name + ".mlmodelc" for name in MODELS} | {
        "Assets.car",
        "AppIcon.icns",
        "PrivacyInfo.xcprivacy",
        "ThirdPartyNotices.txt",
        "PlayerPoseModel-LICENSE.txt",
    }
    require({p.name for p in resources.iterdir()} == expected, "Unexpected public resources.")
    privacy = plistlib.loads((resources / "PrivacyInfo.xcprivacy").read_bytes())
    require(
        privacy["NSPrivacyTracking"] is False and not privacy["NSPrivacyCollectedDataTypes"],
        "Check privacy answers.",
    )
    with Image.open(screenshot) as im:
        require(
            (im.format, im.size, im.mode) == ("PNG", (2560, 1600), "RGB"),
            "Expected opaque Mac screenshot.",
        )
        im.verify()
    with ZipFile(fixture) as z:
        require(
            set(z.namelist()) == {"vina.mp4", "vina.roger.json", "vina.players.json", "CREDITS.txt"}
            and len(z.infolist()) == 4,
            "Unexpected fixture files.",
        )
        with z.open("vina.mp4") as movie:
            digest = hashlib.file_digest(movie, "sha256").hexdigest()
        for filename in ("vina.roger.json", "vina.players.json"):
            require(
                json.loads(z.read(filename))["videoSHA256"] == digest,
                "Annotations belong to another movie.",
            )
        require(
            b"Vicente Alti" in z.read("CREDITS.txt") and z.testzip() is None,
            "Invalid reviewer fixture.",
        )
    headings = re.split(r"^## (.+)\n", (STORE / "listing.md").read_text(), flags=re.MULTILINE)
    fields = dict(zip(headings[1::2], (s.strip() for s in headings[2::2]), strict=True))
    limits = {
        "App name": 30,
        "Subtitle": 30,
        "Promotional text": 170,
        "Description": 4000,
        "Keywords": 100,
        "App Review notes": 4000,
        "What's new": 4000,
    }
    out.mkdir(parents=True, exist_ok=True)
    for field, maximum in limits.items():
        if field == "What's new" and field not in fields:
            continue  # App Store Connect only uses this field for updates.
        value = fields[field]
        size = len(value.encode()) if field in {"Keywords", "App Review notes"} else len(value)
        require(0 < size <= maximum, f"{field} exceeds the App Store field limit or is empty.")
        (out / (field.lower().replace("'", "").replace(" ", "-") + ".txt")).write_text(value + "\n")
    for file in (screenshot, fixture):
        if file.resolve() != (out / file.name).resolve():
            shutil.copyfile(file, out / file.name)
    record = {
        "version": info["CFBundleShortVersionString"],
        "build": info["CFBundleVersion"],
        "bundle": info["CFBundleIdentifier"],
        "architectures": architectures,
        "entitlements": SANDBOX,
        "signing": signer,
        "teamIdentifier": team,
        "intendedPrice": "Free (0.00)",
        "inAppPurchases": False,
        "archiveExecutableSHA256": sha(binary),
        "screenshotSHA256": sha(screenshot),
        "fixtureSHA256": sha(fixture),
    }
    (out / "local-verification.json").write_text(json.dumps(record, indent=2) + "\n")
    if (record["version"], record["build"]) == ("1.2", "6"):
        for name in (
            "listing.md",
            "build-4.md",
            "build-5.md",
            "accessibility-build-5.md",
            "accessibility-build-6.md",
            "accessibility-controls-build-5.json",
            "accessibility-controls-build-6.json",
            "build-6-readiness.md",
            "AppStoreExportOptions.plist",
        ):
            shutil.copyfile(STORE / name, out / name)
        notices = out / "Model notices"
        notices.mkdir(exist_ok=True)
        checklist = (STORE / "submission.md").read_text()
        for name in ("ThirdPartyNotices.txt", "PlayerPoseModel-LICENSE.txt"):
            shutil.copyfile(resources / name, notices / name)
            checklist = checklist.replace(f"(../{name})", f"(Model%20notices/{name})")
        (out / "submission.md").write_text(checklist)
    return record


def package(archive, screenshot, fixture, out, destination):
    """Zip only explicitly staged store materials, regardless of other files in the output folder."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        clean = Path(scratch) / "Submission"
        record = stage(archive, screenshot, fixture, clean)
        pending = Path(scratch) / "kit.zip"
        with ZipFile(pending, "w", ZIP_DEFLATED) as kit:
            for file in sorted(p for p in clean.rglob("*") if p.is_file()):
                kit.write(file, file.relative_to(clean))
        with ZipFile(pending) as kit:
            require(kit.testzip() is None, "Kit entry failed its integrity check.")
            for name in kit.namelist():
                require(kit.read(name) == (clean / name).read_bytes(), f"Kit mismatch for {name}.")
        shutil.copytree(clean, out, dirs_exist_ok=True)
        pending.replace(destination)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "screenshot", "fixture", "out"):
        parser.add_argument(argument, type=Path)
    parser.add_argument(
        "--zip", type=Path, dest="destination", help="Also create and check a publisher ZIP."
    )
    args = vars(parser.parse_args())
    destination = args.pop("destination")
    result = package(**args, destination=destination) if destination else stage(**args)
    print(json.dumps(result, indent=2))

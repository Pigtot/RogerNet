# Build the public Mac viewer with its Core ML models and optional licensed match samples.
import argparse
import hashlib
import json
import os
import platform
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "macos/RogerNet"
SOURCES = PROJECT / "RogerNet"
BUILD = ROOT / "build"


def run(*argv):
    subprocess.run([str(arg) for arg in argv], check=True)


def build(samples):
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp)
        app = stage / "RogerNet.app"
        contents = app / "Contents"
        executable = contents / "MacOS/RogerNet"
        resources = contents / "Resources"
        executable.parent.mkdir(parents=True)
        resources.mkdir()
        run(
            "xcrun",
            "swiftc",
            "-O",
            "-whole-module-optimization",
            "-swift-version",
            "5",
            "-target",
            f"{platform.machine()}-apple-macos14.0",
            "-module-cache-path",
            BUILD / "swift-cache",
            *sorted(SOURCES.rglob("*.swift")),
            "-o",
            executable,
        )
        with (PROJECT / "Info.plist").open("rb") as f:
            info = plistlib.load(f)
        info["CFBundleIdentifier"] = "org.rogernet.studio"
        with (contents / "Info.plist").open("wb") as f:
            plistlib.dump(info, f)
        shutil.copyfile(PROJECT / "PrivacyInfo.xcprivacy", resources / "PrivacyInfo.xcprivacy")
        icon = SOURCES / "Assets.xcassets/AppIcon.appiconset/icon_512x512@2x.png"
        with Image.open(icon) as image:
            image.save(resources / "AppIcon.icns", format="ICNS")
        shutil.copyfile(PROJECT / "ThirdPartyNotices.txt", resources / "ThirdPartyNotices.txt")
        cache = BUILD / "model-cache"
        cache.mkdir(exist_ok=True)
        for stem in ["LongForecast", "GRUForecast", "PINNForecast", "HalfSecondForecast"]:
            package = PROJECT / "Models" / (stem + ".mlpackage")
            if not (package / "Manifest.json").is_file():
                raise FileNotFoundError(
                    f"Missing {package.name}. See macos/RogerNet/README.md for the model archive."
                )
            digest = hashlib.sha256(platform.mac_ver()[0].encode() + platform.machine().encode())
            for file in sorted(p for p in package.rglob("*") if p.is_file()):
                digest.update(
                    file.relative_to(package).as_posix().encode() + b"\0" + file.read_bytes()
                )
            compiled = cache / (digest.hexdigest() + ".mlmodelc")
            if not compiled.is_dir():
                result = stage / (stem + ".mlmodelc")
                run(
                    "xcrun",
                    "swift",
                    "-module-cache-path",
                    BUILD / "swift-cache",
                    PROJECT / "Tools/compile_model.swift",
                    package,
                    result,
                )
                if not compiled.exists():
                    try:
                        result.rename(compiled)
                    except OSError:
                        if not compiled.is_dir():
                            raise
            shutil.copytree(compiled, resources / (stem + ".mlmodelc"))
        if samples:
            target = resources / "MatchSample"
            target.mkdir()
            for stem in ("vina", "djokovic"):
                info = json.loads((samples / f"{stem}.roger.json").read_text())
                players = json.loads((samples / f"{stem}.players.json").read_text())
                movie = samples / f"{stem}.mp4"
                with movie.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if (
                    info["movieFile"] != movie.name
                    or not digest == info["videoSHA256"] == players["videoSHA256"]
                ):
                    raise ValueError(f"Movie and annotations do not match for {stem}")
                for suffix in ("mp4", "roger.json", "players.json"):
                    shutil.copy2(samples / f"{stem}.{suffix}", target)
            shutil.copy2(samples / "FOOTAGE-LICENSES.txt", target)
        run(
            "codesign",
            "--force",
            "--sign",
            "-",
            "--options",
            "runtime",
            "--entitlements",
            PROJECT / "RogerNet.entitlements",
            app,
        )
        run("codesign", "--verify", "--strict", app)
        destination = BUILD / "Public/RogerNet.app"
        destination.parent.mkdir(exist_ok=True)
        previous = stage / "Previous.app"
        if destination.exists():
            os.rename(destination, previous)
        try:
            os.rename(app, destination)
        except BaseException:
            if previous.exists():
                os.rename(previous, destination)
            raise
        print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=Path, help="MatchSample folder from prepare_public_match_samples.py"
    )
    build(parser.parse_args().samples)

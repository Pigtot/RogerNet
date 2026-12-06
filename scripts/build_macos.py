# Build the Mac application with the command-line SDK, including optional private study footage.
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


def snapshot_sources(destination):
    # The model and viewer may be developed in other checkouts or chats during a build.
    # Compile a consistent copy so an edit cannot mix two revisions in one executable.
    for _ in range(3):
        files = {p.relative_to(SOURCES): p.read_bytes() for p in sorted(SOURCES.rglob("*.swift"))}
        if files and files == {
            p.relative_to(SOURCES): p.read_bytes() for p in sorted(SOURCES.rglob("*.swift"))
        }:
            for relative, content in files.items():
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            return [destination / name for name in files], {
                str(name): hashlib.sha256(data).hexdigest() for name, data in files.items()
            }
    raise RuntimeError("The Swift source files kept changing while the build was reading them.")


def build(local, samples=None):
    BUILD.mkdir(exist_ok=True)
    sample_library = ROOT / "outputs/Match Library"
    if local:
        import yaml

        catalog = yaml.safe_load((ROOT / "configs/match_library/movies.yaml").read_text())
        for stem in catalog:
            files = [
                sample_library / f"{stem}.{ext}" for ext in ("mp4", "roger.json", "players.json")
            ]
            if not all(file.is_file() for file in files):
                raise SystemExit(f"Incomplete local match {stem}. See macos/RogerNet/README.md.")
            movie, ball, players = files
            digest = hashlib.sha256(movie.read_bytes()).hexdigest()
            if any(
                json.loads(sidecar.read_text())["videoSHA256"] != digest
                for sidecar in (ball, players)
            ):
                raise SystemExit(f"These observations belong to a different copy of {movie.name}.")
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp)
        app = stage / "RogerNet.app"
        contents = app / "Contents"
        executable = contents / "MacOS/RogerNet"
        resources = contents / "Resources"
        executable.parent.mkdir(parents=True)
        resources.mkdir()
        sources, source_hashes = snapshot_sources(stage / "Swift")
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
            *sources,
            "-o",
            executable,
        )
        with (PROJECT / "Info.plist").open("rb") as f:
            info = plistlib.load(f)
        info["CFBundleIdentifier"] = "org.rogernet.studio.local" if local else "org.rogernet.studio"
        with (contents / "Info.plist").open("wb") as f:
            plistlib.dump(info, f)
        shutil.copyfile(PROJECT / "PrivacyInfo.xcprivacy", resources / "PrivacyInfo.xcprivacy")
        icon = SOURCES / "Assets.xcassets/AppIcon.appiconset/icon_512x512@2x.png"
        with Image.open(icon) as image:
            image.save(resources / "AppIcon.icns", format="ICNS")
        shutil.copyfile(PROJECT / "ThirdPartyNotices.txt", resources / "ThirdPartyNotices.txt")
        shutil.copyfile(
            PROJECT / "PlayerPoseModel-LICENSE.txt", resources / "PlayerPoseModel-LICENSE.txt"
        )
        cache = BUILD / "model-cache"
        cache.mkdir(exist_ok=True)
        packages = [
            PROJECT / "Models" / f"{stem}.mlpackage"
            for stem in (
                "LongForecast",
                "GRUForecast",
                "PINNForecast",
                "HalfSecondForecast",
            )
        ]
        pose = PROJECT / "Models/PlayerPoseForecast.mlpackage"
        if pose.is_dir():
            packages.append(pose)
        # The private stability model retains the public outputs through two seconds.
        # The public build compiles the separately supplied package and half-second specialist.
        stable = ROOT / "outputs/native-model/ball-stability-selected/LongForecast.mlpackage"
        if local and stable.is_dir():
            packages = [stable if p.stem == "LongForecast" else p for p in packages]
        local_pose = ROOT / "outputs/native-model/live-pose/PlayerPoseForecast.mlpackage"
        revised_pose = (
            ROOT / "outputs/native-model/pose-motion-context-selected/PlayerPoseForecast.mlpackage"
        )
        if revised_pose.is_dir():
            local_pose = revised_pose
        tuned_pose = ROOT / "outputs/native-model/pose-shape-tuned/PlayerPoseForecast.mlpackage"
        if tuned_pose.is_dir():
            local_pose = tuned_pose
        if local and local_pose.is_dir():
            packages.append(local_pose)
        local_tracker = ROOT / "outputs/ball-heatmap-selected/VideoBallHeatmap.mlpackage"
        if local and local_tracker.is_dir():
            packages.append(local_tracker)
        for package in packages:
            stem = package.stem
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
            target = (
                resources / "LocalStudy" if package in (local_pose, local_tracker) else resources
            )
            target.mkdir(exist_ok=True)
            shutil.copytree(compiled, target / (stem + ".mlmodelc"))
        if local:
            ranker = ROOT / "outputs/ball-ranker-selected/BallRanker.json"
            if ranker.is_file():
                shutil.copy2(ranker, resources / "BallRanker.json")
            library = resources / "LocalStudy"
            library.mkdir(exist_ok=True)
            hint_model = ROOT / "outputs/racket-hits/ContactTiming.bin"
            if hint_model.is_file():
                shutil.copy2(hint_model, library / hint_model.name)
            courts = json.loads((ROOT / "configs/match_library/court_frames.json").read_text())[
                "movies"
            ]
            for stem in catalog:
                track = sample_library / f"{stem}.roger.json"
                metadata = json.loads(track.read_text())
                movie = metadata["movieFile"]
                if Path(movie).name != movie:
                    raise ValueError("A sample movie must be in the same folder as its track")
                shutil.copy2(track, library / track.name)
                shutil.copy2(sample_library / movie, library / movie)
                player_track = (sample_library / movie).with_suffix(".players.json")
                shutil.copy2(player_track, library / player_track.name)
                court = courts.get(stem)
                if court and court["sha256"] == metadata["videoSHA256"]:
                    corner_file = (library / movie).with_suffix(".court.json")
                    # Every registration in this library was traced at seven seconds.
                    # Preserve the observation time so replay cannot use future geometry.
                    corner_file.write_text(json.dumps({**court, "referenceTime": 7.0}))
        if samples:
            from embed_public_match_samples import embed

            embed(samples, resources / "MatchSample")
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
        destination = BUILD / ("Local" if local else "Public") / "RogerNet.app"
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
        (destination.parent / "Sources.json").write_text(json.dumps(source_hashes, indent=2) + "\n")
        print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Include locally acquired match clips and the match model",
    )
    parser.add_argument("--samples", type=Path, help="Include prepared public match samples")
    args = parser.parse_args()
    build(args.local, args.samples)

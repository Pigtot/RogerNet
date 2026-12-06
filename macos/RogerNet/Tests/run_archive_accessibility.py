# Verify archived 1.2 builds and check controls without opening a window.
import argparse
import hashlib
import json
import platform
import plistlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
# Each release pins its own source, binary and Swift test harness.
BUILDS = {
    "5": (
        "Tuned Candidate",
        "c859a98b2490684bd54800097bcbda48ba67fbd18566dab59322001ee94d8964",
        "0a4e1e95de73322642851eade1c0157b7c60501179ba5357c4a5852d5a2a61dd",
    ),
    "6": (
        "Build 6",
        "afe0a94c292a0c70d7a5b9f52b1f3b2524af39e13ffdd631e17fb1489ff1aec8",
        "3149be61512662d1c8b39a6bada8763389fa1ae7eace5a64427dd1a28e916bd4",
    ),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, description):
    if not ok:
        raise ValueError(description)


def main():
    parser = argparse.ArgumentParser(description="Verify a frozen RogerNet accessibility review.")
    parser.add_argument("build", choices=BUILDS)
    parser.add_argument(
        "--out", type=Path, help="Write a separate review without replacing the archived results."
    )
    args = parser.parse_args()
    build = args.build
    folder, expected_manifest, expected_binary = BUILDS[build]
    candidate = ROOT / "build/App Store Review" / folder
    source = candidate / "Source"
    app = candidate / "RogerNet.xcarchive/Products/Applications/RogerNet.app"
    fixture_movie = candidate.parent / "Fixture/vina.mp4"
    # Build 5 used the local harness. Build 6 froze its harness in the source manifest.
    test = (
        Path(__file__).with_name("CheckNoWindowAccessibility.swift")
        if build == "5"
        else source / "Tests/CheckBuild6Accessibility.swift"
    )
    out = args.out or candidate / "Accessibility-NoWindow"

    manifest = candidate / "source-sha256.json"
    require(
        sha(manifest) == expected_manifest,
        f"Unexpected build {build} source manifest.",
    )
    hashes = json.loads(manifest.read_bytes())
    for rel, digest in hashes.items():
        require(sha(source / rel) == digest, f"Changed release source file {rel}.")
    swift = sorted((source / "RogerNet").rglob("*.swift"))
    require(all(p.relative_to(source).as_posix() in hashes for p in swift), "Extra Swift source.")
    executable = sha(app / "Contents/MacOS/RogerNet")
    require(
        executable == expected_binary,
        "Unexpected archived executable.",
    )
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    require(
        (info["CFBundleIdentifier"], info["CFBundleShortVersionString"], info["CFBundleVersion"])
        == ("org.rogernet.studio", "1.2", build),
        f"Expected the public 1.2 build {build} archive.",
    )
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    fixture_zip = candidate / "Submission/RogerNet-review-fixture.zip"
    require(
        sha(fixture_zip) == "0a753bd4f31a27c0767be2140d0155ed03c8d6877b0497f80c14c6c6beb6ef1f",
        "Unexpected review fixture.",
    )
    with ZipFile(fixture_zip) as fixture:
        for name in ("vina.mp4", "vina.roger.json", "vina.players.json"):
            with fixture.open(name) as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == sha(fixture_movie.with_name(name)),
                    name,
                )

    out.mkdir(parents=True, exist_ok=True)
    tool = out / "check-no-window"
    with (out / "test-build.log").open("w") as log:
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-swift-version",
                "5",
                "-parse-as-library",
                "-D",
                "ROGERNET_UI_BENCHMARK",
                "-module-cache-path",
                ROOT / "build/swift-cache",
                *swift,
                test,
                "-o",
                tool,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    runs = []
    for scheme in ("light", "dark"):
        with (out / f"{scheme}.stderr").open("w") as log:
            result = subprocess.check_output(
                [tool, app / "Contents/Resources", fixture_movie, scheme], stderr=log
            )
        runs.append(json.loads(result))

    record = {
        "version": "1.2",
        "build": build,
        "executableSHA256": executable,
        "sourceManifestSHA256": sha(manifest),
        "filesVerifiedInManifest": len(hashes),
        "fixtureZipSHA256": sha(fixture_zip),
        "harnessSHA256": sha(test),
        "macOS": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "xcode": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
        "runs": runs,
    }
    # Only replace the previous evidence once both appearances completed successfully.
    output = out / "control-results.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()

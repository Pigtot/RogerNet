# Run Apple's real XCTest accessibility audit in an isolated app copy and disposable UI test target.
import argparse
import base64
import json
import plistlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def write_summary(report, path):
    """Retain one entry per Apple finding, without process IDs or changing memory addresses."""
    findings = []
    for issue in report["issues"]:
        lines = issue["element"].splitlines()
        element = lines[0].removeprefix("Attributes: ") if lines else ""
        element = re.sub(r", 0x[\da-fA-F]+", "", element)
        children = []
        for line in lines[3:]:
            if line.startswith("Path to element:"):
                break
            if len(children) < 2 and line.strip():
                children.append(re.sub(r", 0x[\da-fA-F]+", "", line.strip()))
        findings.append({**issue, "element": element or None, "firstDescendants": children})
    path.write_text(json.dumps({"screens": report["screens"], "issues": findings}, indent=2) + "\n")


def run(app, movie, output, hierarchy=False, appearance=None):
    output.mkdir(parents=True, exist_ok=True)
    # Keep existing RogerNet windows and the user's saved library outside this audit.
    # XCUITest runs in a separate process. Keep its working directory and fixture in
    # temporary storage so macOS never needs to grant it access to Desktop or Documents.
    work = Path(tempfile.mkdtemp(prefix="roger-ax-", dir="/private/tmp"))
    run_files = output / work.name
    run_files.mkdir()
    fixture = work / movie.name
    shutil.copyfile(movie, fixture)

    clone = work / "RogerNet Audit.app"
    shutil.copytree(app, clone, symlinks=True)
    info = clone / "Contents/Info.plist"
    metadata = plistlib.loads(info.read_bytes())
    metadata["CFBundleIdentifier"] = "org.rogernet.studio.audit." + work.name.replace("_", "-")
    info.write_bytes(plistlib.dumps(metadata))
    entitlements = Path(__file__).resolve().parents[1] / "RogerNet.entitlements"
    subprocess.run(
        [
            "codesign",
            "--force",
            "--sign",
            "-",
            "--options",
            "runtime",
            "--entitlements",
            entitlements,
            clone,
        ],
        check=True,
    )
    project = work / "Audit.xcodeproj"
    project.mkdir()
    shutil.copyfile(
        Path(__file__).with_name("AccessibilityAudit.swift"), work / "AccessibilityAudit.swift"
    )
    (work / "AuditConfig.plist").write_bytes(
        plistlib.dumps(
            {
                "app": str(clone),
                "movie": str(fixture),
                "hierarchy": "1" if hierarchy else "0",
                **({"appearance": appearance} if appearance else {}),
            }
        )
    )
    objects = {}

    def add(i, isa, **kwargs):
        key = f"{i:024X}"
        objects[key] = dict(isa=isa, **kwargs)
        return key

    source = add(
        1,
        "PBXFileReference",
        path="AccessibilityAudit.swift",
        lastKnownFileType="sourcecode.swift",
        sourceTree="<group>",
    )
    config = add(
        2,
        "PBXFileReference",
        path="AuditConfig.plist",
        lastKnownFileType="text.plist.xml",
        sourceTree="<group>",
    )
    prod = add(
        3,
        "PBXFileReference",
        path="Audit.xctest",
        explicitFileType="wrapper.cfbundle",
        sourceTree="BUILT_PRODUCTS_DIR",
    )
    product_group = add(4, "PBXGroup", children=[prod], name="Products", sourceTree="<group>")
    group = add(5, "PBXGroup", children=[source, config, product_group], sourceTree="<group>")
    src_build = add(6, "PBXBuildFile", fileRef=source)
    cfg_build = add(7, "PBXBuildFile", fileRef=config)

    def phase(i, kind, entries):
        return add(
            i,
            kind,
            buildActionMask="2147483647",
            files=entries,
            runOnlyForDeploymentPostprocessing="0",
        )

    phases = [
        phase(8, "PBXSourcesBuildPhase", [src_build]),
        phase(9, "PBXFrameworksBuildPhase", []),
        phase(10, "PBXResourcesBuildPhase", [cfg_build]),
    ]

    def settings(i, values):
        c = add(i, "XCBuildConfiguration", name="Debug", buildSettings=values)
        return add(
            i + 1,
            "XCConfigurationList",
            buildConfigurations=[c],
            defaultConfigurationIsVisible="0",
            defaultConfigurationName="Debug",
        )

    target_config = settings(
        11,
        {
            "PRODUCT_NAME": "Audit",
            # Separate concurrent audits must not share XCTest's runner identity.
            "PRODUCT_BUNDLE_IDENTIFIER": "org.rogernet.accessibilityaudit."
            + work.name.replace("_", "-"),
            "GENERATE_INFOPLIST_FILE": "YES",
            "SWIFT_VERSION": "5.0",
            "MACOSX_DEPLOYMENT_TARGET": "14.0",
            "CODE_SIGN_STYLE": "Manual",
            "CODE_SIGN_IDENTITY": "-",
            "SDKROOT": "macosx",
        },
    )
    proj_config = settings(13, {"SDKROOT": "macosx", "MACOSX_DEPLOYMENT_TARGET": "14.0"})
    target = add(
        15,
        "PBXNativeTarget",
        name="Audit",
        productName="Audit",
        productReference=prod,
        productType="com.apple.product-type.bundle.ui-testing",
        buildConfigurationList=target_config,
        buildPhases=phases,
        buildRules=[],
        dependencies=[],
    )
    origin = add(
        16,
        "PBXProject",
        attributes={"LastUpgradeCheck": "2700"},
        buildConfigurationList=proj_config,
        compatibilityVersion="Xcode 14.0",
        developmentRegion="en",
        knownRegions=["en", "Base"],
        mainGroup=group,
        productRefGroup=product_group,
        projectDirPath="",
        projectRoot="",
        targets=[target],
    )
    project.joinpath("project.pbxproj").write_bytes(
        plistlib.dumps(
            {
                "archiveVersion": "1",
                "classes": {},
                "objectVersion": "56",
                "objects": objects,
                "rootObject": origin,
            }
        )
    )
    schemedir = project / "xcshareddata/xcschemes"
    schemedir.mkdir(parents=True)
    ref = f'<BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{target}" BuildableName="Audit.xctest" BlueprintName="Audit" ReferencedContainer="container:Audit.xcodeproj"/>'
    (schemedir / "Audit.xcscheme").write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="2700" version="1.7">
  <BuildAction><BuildActionEntries><BuildActionEntry buildForTesting="YES">{ref}</BuildActionEntry></BuildActionEntries></BuildAction>
  <TestAction buildConfiguration="Debug"><Testables><TestableReference skipped="NO">{ref}</TestableReference></Testables></TestAction>
</Scheme>""")
    print(work, flush=True)
    command = [
        "xcodebuild",
        "-project",
        project,
        "-scheme",
        "Audit",
        "-destination",
        "platform=macOS,arch=arm64",
        "-derivedDataPath",
        work / "DerivedData",
        "-resultBundlePath",
        work / "Audit.xcresult",
        "-test-timeouts-enabled",
        "YES",
        "-default-test-execution-time-allowance",
        "90",
        "-maximum-test-execution-time-allowance",
        "150",
        "-parallel-testing-enabled",
        "NO",
        "test",
    ]
    with subprocess.Popen(
        command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        count = 0
        for line in process.stdout:
            # Xcode can prefix an XCTest print with a timestamp. Ignore Swift compiler
            # diagnostics that quote the source line containing the same marker.
            marker = re.search(r"(?:^|\s)(ROGERNET_[A-Z_]+ .*)", line)
            if marker:
                line = marker.group(1)
            if line.startswith("ROGERNET_AUDIT_JSON "):
                payload = line.split("ROGERNET_AUDIT_JSON ", 1)[1].strip()
                (run_files / "AuditResults.json").write_bytes(base64.b64decode(payload))
            elif line.startswith("ROGERNET_HIERARCHY_FILE "):
                report = Path(line.split()[1])
                if report.name.startswith("RogerNet-tree-") and report.suffix == ".json":
                    shutil.copyfile(report, run_files / "Hierarchy.json")
            elif line.startswith("ROGERNET_PLAYERS_TREE "):
                payload = line.split("ROGERNET_PLAYERS_TREE ", 1)[1].strip()
                (run_files / "Players-tree.txt").write_bytes(base64.b64decode(payload))
            elif line.startswith("ROGERNET_SCREEN_PNG "):
                count += 1
                png = Path(line.split("ROGERNET_SCREEN_PNG ", 1)[1].strip())
                if png.name.startswith("RogerNet-audit-") and png.suffix == ".png":
                    shutil.copyfile(png, run_files / f"Screen-{count}.png")
            else:
                print(line, end="", flush=True)
        code = process.wait()
    if (work / "Audit.xcresult/Info.plist").is_file():
        shutil.copytree(work / "Audit.xcresult", run_files / "Audit.xcresult")
    if hierarchy:
        result = run_files / "Hierarchy.json"
        if result.is_file():
            shutil.copyfile(result, output / result.name)
        if code or not result.is_file():
            raise SystemExit(code or 1)
        states = json.loads(result.read_text())
        for state in states:
            print(f"{state['state']} returned {len(state['apple'])} parent/child findings.")
        if any(state["apple"] for state in states):
            raise SystemExit(1)
        return
    raw_report = run_files / "AuditResults.json"
    if not raw_report.is_file():
        raise SystemExit(code or 1)
    report = json.loads(raw_report.read_text())
    write_summary(report, run_files / "Findings.json")
    shutil.copyfile(raw_report, output / "AuditResults.json")
    shutil.copyfile(run_files / "Findings.json", output / "Findings.json")
    print(
        f"Apple audited {len(report['screens'])} screens and returned {len(report['issues'])} findings."
    )
    if code:
        raise SystemExit(code)
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--appearance",
        choices=["Light", "Dark"],
        help="Request this appearance for the isolated app only.",
    )
    parser.add_argument(
        "--hierarchy",
        action="store_true",
        help="Compare Apple's parent/child audit across inspector states.",
    )
    for key in ("app", "movie", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(
        args.app.resolve(),
        args.movie.resolve(),
        args.output.resolve(),
        args.hierarchy,
        args.appearance,
    )

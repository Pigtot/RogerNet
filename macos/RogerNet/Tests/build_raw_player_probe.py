# Build an instrumented QA executable from a specific before/after Swift source snapshot.
import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("sources", type=Path)
parser.add_argument("binary", type=Path)
args = parser.parse_args()
tests = Path(__file__).resolve().parent
cache = args.binary.resolve().parent / "swift-cache"
cache.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    fingerprints = {}
    player_source = next(args.sources.rglob("PlayerView.swift"))
    player_text = player_source.read_text()
    native_poses = "@objc private func refreshOverlays(" in player_text
    dedicated_ball = native_poses or "@objc private func refreshBall(" in player_text
    for src in sorted(args.sources.rglob("*.swift")):
        raw = src.read_bytes()
        fingerprints[str(src.relative_to(args.sources))] = hashlib.sha256(raw).hexdigest()
        content = raw.decode()
        if src.name == "PlayerView.swift":
            marker = "let current = studio.drawnPlayers"
            if content.count(marker) != 1:
                raise ValueError("Cannot locate the exact production player Canvas drawing path.")
            content = content.replace(
                marker,
                marker + "\n                    RawCanvasMeter.shared.record(studio.time, current)",
            )
            if dedicated_ball:
                current_marker = (
                    "// The movie layer has committed its overlays for this decoded frame."
                )
                marker = (
                    current_marker
                    if current_marker in content
                    else (
                        "// The movie layer has committed the trail and circle for this presentation timestamp."
                    )
                )
                if content.count(marker) != 1:
                    raise ValueError("Cannot locate the native ball-layer commit")
                hook = """
                    let qaCenter: BallObservation? = {
                        guard let box = ring.path?.boundingBoxOfPath, let mark=painted, rect.width>0, rect.height>0 else { return nil }
                        return BallObservation(time:mark.time,x:(box.midX-rect.minX)/rect.width,y:(rect.maxY-box.midY)/rect.height)
                    }()
                    let qaMedia = studio.player.currentTime().seconds
                    RawCanvasMeter.shared.recordBallPaint(RawBallPaint(host:CACurrentMediaTime(),media:qaMedia.isFinite ? qaMedia : nil,
                        displayedPTS:stamp,intendedHost:display.targetTimestamp,ball:qaCenter))
                """
                if native_poses:
                    hook = hook.replace("display.targetTimestamp", "RawMovieDriver.targetHost")
                    hook += """
                    if studio.playsMoviePoses {
                        let checkedNear = checkMoviePose(figures?.nearPose, side:"Near", lead:lead, crop:rect, size:studio.size,
                            container:nearFigure.layer, outline:nearFigure.outline, limbs:nearFigure.limbs,
                            dots:nearFigure.dots, label:nearFigure.label)
                        let checkedFar = checkMoviePose(figures?.farPose, side:"Far", lead:lead, crop:rect, size:studio.size,
                            container:farFigure.layer, outline:farFigure.outline, limbs:farFigure.limbs,
                            dots:farFigure.dots, label:farFigure.label)
                        RawCanvasMeter.shared.recordMoviePoses(RawMoviePosePaint(displayedPTS:stamp,host:CACurrentMediaTime(),
                            issue:figures.map { $0.t - (lead ?? 0) }, near:checkedNear, far:checkedFar,
                            fromDisplayLink:!RawMovieDriver.drivingHidden))
                    }
                    """
                    content = content.replace(
                        "presentOverlays(at: pts, from: studio)",
                        "RawMovieDriver.targetHost = display.targetTimestamp\n        presentOverlays(at: pts, from: studio)",
                    )
                    # With a locked display AVFoundation still delivers actual decoded PTS
                    # to the independent QA video output. Only the explicit test flag drives
                    # the same production commit method from that real buffer.
                    content = content.replace(
                        "self.studio = studio",
                        """self.studio = studio
                        RawMovieDriver.figuresAreHidden = { [weak self] in
                            self?.nearFigure.layer.isHidden == true && self?.farFigure.layer.isHidden == true
                        }
                        RawMovieDriver.hiddenFrame = { [weak self, weak studio] pts in
                            guard let self, let studio, self.window != nil, self.item === studio.player.currentItem,
                                  studio.playsMovieBall || studio.playsMoviePoses else { return }
                            self.presentOverlays(at:pts, from:studio)
                        }
                        """,
                    )
                content = content.replace(marker, hook)
            if "PoseDrawing.draw(pose, predicted: future" in content:
                # Capture only the on-court commands after their production visibility guards.
                # A zero-limb figure cannot count, even when a model result exists.
                additions = {
                    "Canvas { context, _ in": """Canvas { context, _ in
                    let qaHost = CACurrentMediaTime()
                    let qaTime = studio.player.currentTime().seconds
                    var qaBall: BallObservation?, qaNear: Double?, qaFar: Double?
                    var qaNearLimbs = 0, qaFarLimbs = 0, qaLongKnots = 0
                    var qaLongIssue: Double?
                    var qaNearFingerprint: String?, qaFarFingerprint: String?
                    defer {
                        RawCanvasMeter.shared.recordPaint(RawPaint(host:qaHost, media:qaTime.isFinite ? qaTime : nil,
                            ball:qaBall,nearTarget:qaNear,farTarget:qaFar,nearLimbs:qaNearLimbs,farLimbs:qaFarLimbs,
                            longBallIssue:qaLongIssue,longBallKnots:qaLongKnots,
                            nearPoseFingerprint:qaNearFingerprint,farPoseFingerprint:qaFarFingerprint))
                    }
                    """,
                    "RibbonTip.circle.draw(at: tip, radius: 4.2, color: color, in: ctx)": """RibbonTip.circle.draw(at: tip, radius: 4.2, color: color, in: ctx)
                            qaBall = BallObservation(time: latest.time, x: Double(tip.x / size.width), y: Double(tip.y / size.height))""",
                    "PoseDrawing.draw(pose, predicted: future, color: color, in: ctx) { coord($0.x, $0.y) }": """PoseDrawing.draw(pose, predicted: future, color: color, in: ctx) { coord($0.x, $0.y) }
                                let qaLimbs = PlayerPose.limbs.filter { pose.joints[$0.0] != nil && pose.joints[$0.1] != nil }.count
                                if future && qaLimbs > 0 && studio.poseLead == 3 {
                                    if studio.isPlaying && !studio.isCheckingPose {
                                        let cutoff = frame.t - studio.poseLead
                                        let source = studio.playerPoseFrame(at:position)
                                        precondition(cutoff <= position + 1e-7 && abs((source?.t ?? -.infinity) - cutoff) <= 1e-7,
                                                     "Pose paint used an unobserved or replaced source sample")
                                    }
                                    if side == "Near" { qaNear=frame.t; qaNearLimbs=qaLimbs; qaNearFingerprint=rawPoseFingerprint(pose) }
                                    else { qaFar=frame.t; qaFarLimbs=qaLimbs; qaFarFingerprint=rawPoseFingerprint(pose) }
                                }""",
                }
                long_stroke = (
                    "ForecastRibbon.draw(run, smoothed: true, color: method.trailColor, in: ctx)"
                )
                gradient_stroke = "ForecastRibbon.draw(run, smoothed: true, color: method.trailColor, style: style(studio.lead, method.trailTip), in: ctx)"
                highlighter_stroke = "ForecastRibbon.draw(run, smoothed: true, color: method.trailColor, style: ink, in: ctx)"
                if highlighter_stroke in content:
                    gradient_stroke = highlighter_stroke
                if gradient_stroke in content:
                    long_stroke = gradient_stroke
                if long_stroke in content:
                    additions[long_stroke] = (
                        long_stroke
                        + """
                            if run.count >= 2, run.last?.time == 3, studio.lead == 3 {
                                qaLongKnots = run.count
                                qaLongIssue = studio.issuedCutoff
                            }
                    """
                    )
                for anchor, replacement in additions.items():
                    if content.count(anchor) != 1:
                        raise ValueError(f"Cannot locate live overlay command {anchor}")
                    content = content.replace(anchor, replacement)
        if src.name == "Studio.swift":
            # The original implementation shared cuts between the two tracking tasks.
            field = "playerCutTimes" if "private var playerCutTimes:" in content else "cutTimes"
            content += f"\nextension Studio {{ var rawQACuts: [Double] {{ {field} }} }}\n"
            content += f"\nextension Studio {{ var rawQADedicatedBall: Bool {{ {str(dedicated_ball).lower()} }} }}\n"
            content += f"\nextension Studio {{ var rawQANativePoses: Bool {{ {str(native_poses).lower()} }} }}\n"
            if "var showsTimedBallTrail:" in content:
                content += """
                extension Studio {
                    func rawQAEnableLongBall() -> Bool {
                        guard usesRawBall, !useReviewedMarks else { return false }
                        lead = 3
                        showForecastEndpoint = true
                        update(at: time)
                        return showsTimedBallTrail && lead == 3
                    }
                }
                """
            else:
                content += "\nextension Studio { func rawQAEnableLongBall() -> Bool { false } }\n"
            if "func setPlayerPoses" in content and "var predictedPose:" in content:
                figure = (
                    "let frame = predictedPose(at: position)"
                    if "func predictedPose(at position: Double)" in content
                    else """
                    guard !isPlaying || playerPoseFrame(at: position)?.t == playerPoseFrame(at: time)?.t else { return (nil, nil) }
                    let frame = predictedPose
                    """
                )
                content += f"""
                extension Studio {{
                    func rawQAFigure(at position: Double) -> (near: Double?, far: Double?) {{
                        {figure}
                        guard let frame else {{ return (nil, nil) }}
                        return (frame.nearPose == nil ? nil : frame.t - poseLead,
                                frame.farPose == nil ? nil : frame.t - poseLead)
                    }}
                }}
                """
                content += """
                // Compare the exact joint coordinates actually drawn with independent, prefix-only replay.
                // Fixed joint order and IEEE 754 bits make this QA fingerprint stable across processes.
                func rawPoseFingerprint(_ pose: PlayerPose) -> String {
                    var hash: UInt64 = 14695981039346656037
                    for joint in PlayerPoseTransformer.joints {
                        let point = pose.joints[joint]
                        for word in [point?.x.bitPattern ?? UInt64.max, point?.y.bitPattern ?? UInt64.max] {
                            hash = (hash ^ word) &* 1099511628211
                        }
                    }
                    return String(hash, radix:16)
                }
                extension Studio {
                    var rawQAPoseCuts: [Double] { poseCuts }
                    func rawQAPoseEvidence() async throws -> [RawPoseEvidence] {
                        guard let worker = poseWorker else { return [] }
                        let rows = poseRows, cuts = poseCuts
                        var evidence: [RawPoseEvidence] = []
                        for (i, row) in rows.enumerated() {
                            let scene = cuts.last { $0 <= row.t } ?? 0
                            let prefix = Array(rows[...i].reversed().prefix { $0.t >= max(scene, row.t - 30) }.reversed())
                            let result = try await worker.run(prefix, at: row.t, since: scene)
                            func linked(_ projections: [PlayerPoseProjection]) -> Bool {
                                guard let pose = projections.first(where: { $0.horizon == 3 })?.pose else { return false }
                                return PlayerPose.limbs.contains { pose.joints[$0.0] != nil && pose.joints[$0.1] != nil }
                            }
                            evidence.append(RawPoseEvidence(t:row.t,observedNear:row.nearPose != nil,observedFar:row.farPose != nil,
                                forecastNear:linked(result.near),forecastFar:linked(result.far),
                                nearPoseFingerprint:result.near.first(where: { $0.horizon == 3 }).map { rawPoseFingerprint($0.pose) },
                                farPoseFingerprint:result.far.first(where: { $0.horizon == 3 }).map { rawPoseFingerprint($0.pose) }))
                        }
                        return evidence
                    }
                    func rawQAEnablePoses() -> Bool {
                        guard hasPoseModel else { return false }
                        setUseReviewedMarks(false)
                        setPlayerPoses(true)
                        figureMode = .predicted
                        poseLead = 3
                        inspectorSubject = .players
                        return showPlayerPoses && showPlayers && showObservations && !useReviewedMarks
                    }
                }
                """
            else:
                content += """
                extension Studio {
                    func rawQAEnablePoses() -> Bool { false }
                    func rawQAFigure(at position: Double) -> (near: Double?, far: Double?) { (nil, nil) }
                    var rawQAPoseCuts: [Double] { [] }
                    func rawQAPoseEvidence() async throws -> [RawPoseEvidence] { [] }
                }
                """

        (root / src.name).write_text(content)
    subprocess.run(
        [
            "swiftc",
            "-O",
            "-whole-module-optimization",
            "-parse-as-library",
            "-DROGERNET_UI_BENCHMARK",
            *(["-DROGERNET_MOVIE_POSES"] if native_poses else []),
            "-swift-version",
            "5",
            "-target",
            f"{platform.machine()}-apple-macos14.0",
            "-module-cache-path",
            str(cache),
            *sorted(root.glob("*.swift")),
            *([tests / "CapturePoseLayers.swift"] if native_poses else []),
            tests / "MeasureRawPlayers.swift",
            "-o",
            args.binary,
        ],
        check=True,
    )
    fingerprints["qa_harness"] = hashlib.sha256(
        (tests / "MeasureRawPlayers.swift").read_bytes()
    ).hexdigest()
    if native_poses:
        fingerprints["qa_native_pose_geometry"] = hashlib.sha256(
            (tests / "CapturePoseLayers.swift").read_bytes()
        ).hexdigest()
    args.binary.with_suffix(".sources.json").write_text(json.dumps(fingerprints, indent=2) + "\n")

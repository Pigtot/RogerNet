// Check target review against native video, scanner and model output without opening a window.
// Compile with app sources and -D ROGERNET_UI_BENCHMARK, then pass the local .app path.
import AppKit
import AVFoundation

@main @MainActor enum CheckSynchronizedReview {
    static func main() async {
        NSApplication.shared.setActivationPolicy(.prohibited)
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func run() async throws {
        guard CommandLine.arguments.count == 2 else { throw StudioError("Pass the local .app.") }
        let app = URL(fileURLWithPath: CommandLine.arguments[1])
        let s = Studio(resources: app.appendingPathComponent("Contents/Resources"), rememberWorkspace: false)
        func wait(_ phase: String, _ condition: () -> Bool) async throws {
            let deadline = ContinuousClock.now.advanced(by: .seconds(100))
            while s.isSeeking || !condition() {
                if let error = s.error ?? s.scanIssue ?? s.poseIssue { throw StudioError(error) }
                if ContinuousClock.now > deadline {
                    throw StudioError("Timed out at \(phase), movie \(s.time), ball \(String(describing: s.issuedCutoff)), pose \(String(describing: s.predictedPose?.t))")
                }
                try await Task.sleep(for: .milliseconds(35))
            }
        }
        func source() async throws {
            try await wait("paired input") {
                s.ready && s.finishedScans(at: 8.3) && s.measuredPausedPose && s.canCheckTogether &&
                abs(s.time - 8.3) < 1e-6 && !s.computingPlayerPose
            }
        }
        s.openShotDemo()
        try await source()
        for fromBall in [true, false] {
            let path = s.ballTrail
            guard let pose = s.predictedPose, path.count > 2 else { throw StudioError("Missing input forecasts.") }
            if fromBall { s.checkBallTrail() } else { s.checkPose() }
            try await wait("shared target") {
                abs(s.time - 11.3) < 1e-6 && s.checkedVideoPose != nil && !(s.heldBallReview?.distances.isEmpty ?? true)
            }
            guard s.isCombinedReview, s.showsMovieFigures, s.showsTimedBallTrail,
                  s.movieBallPath(for: s.method) == path, s.predictedPose == pose,
                  s.frozen?.observationSource == "Ball tracked from video", s.targetMark == nil,
                  s.comparison == nil, s.reviewDescription?.contains("original image") == true else {
                throw StudioError("Lost an issued layer or scored a detection as a reviewed mark.")
            }
            s.returnToPose()
            try await source()
            guard s.frozen == nil, !s.isCheckingPose, s.checkedVideoPose == nil else {
                throw StudioError("Returning left old measurements or forecasts attached.")
            }
        }
        s.checkPose(alsoCheckBall: false)
        try await wait("players only") { s.checkedVideoPose != nil }
        guard s.showsMovieFigures, s.frozen == nil, s.movieBallPath(for: s.method).isEmpty else {
            throw StudioError("Players-only review showed an unrelated ball forecast.")
        }
        s.returnToPose()
        try await source()
        s.checkBallTrail(alsoCheckPose: false)
        try await wait("ball only") { abs(s.time - 11.3) < 1e-6 }
        guard !s.isCheckingPose, !s.showsMovieFigures, s.movieBallPath(for: s.method).count > 2 else {
            throw StudioError("Ball-only review lost the trail or showed a later player forecast.")
        }
        s.hold()
        // An arbitrary seek falls inside the same movie sample, but issues the
        // ball forecast at a different time. Equal lead selectors are insufficient.
        s.seek(8.305)
        try await wait("different issue times") { s.measuredPausedPose && s.canCheckBallTrail && s.canCheckPose }
        guard let at = s.issuedCutoff, let pose = s.predictedPose,
              abs(at + 3 - pose.t) > 0.001, !s.canCheckTogether else {
            throw StudioError("The unequal-time fixture did not stay independent.")
        }
        s.checkPose()
        try await wait("fallback") { s.checkedVideoPose != nil }
        guard !s.isCombinedReview, s.frozen == nil, s.reviewDescription?.hasPrefix("Players only") == true else {
            throw StudioError("An unmatched target was paired or mislabeled.")
        }
        guard let reviewed = s.clips.first(where: { $0.url.lastPathComponent == "FZVowjaH2Aw.mp4" }),
              let file = reviewed.track else { throw StudioError("Missing reviewed Korda clip.") }
        s.setUseReviewedMarks(true)
        s.select(reviewed, openingAt: 5)
        try await wait("reviewed source") { s.canCheckBallTrail && abs(s.time - 5) < 1e-6 }
        guard s.checkedVideoPose == nil, !s.isCheckingPose else { throw StudioError("Stale pose after clip change.") }
        s.checkBallTrail(alsoCheckPose: false)
        try await wait("reviewed endpoint") { abs(s.time - 8) < 1e-6 }
        guard s.targetMark != nil, s.comparison != nil, s.frozen?.observationSource == s.observationsLabel,
              !s.movieBallPath(for: s.method).isEmpty else { throw StudioError("Reviewed endpoint lost its source or score.") }

        // Insert a known cut in memory. No sidecar or movie on disk changes.
        let cut = TrackFile(schema: file.schema, title: file.title, source: file.source, movieFile: file.movieFile,
                            width: file.width, height: file.height, startTime: 5, duration: file.duration,
                            observations: file.observations, cuts: (file.cuts + [6]).sorted(),
                            observationSource: file.observationSource)
        s.select(Clip(url: reviewed.url, track: cut, origin: reviewed.origin), openingAt: 5)
        try await wait("before cut") { s.canCheckBallTrail && abs(s.time - 5) < 1e-6 }
        s.checkBallTrail()
        try await wait("after cut") { abs(s.time - 8) < 1e-6 }
        guard s.frozen == nil, !s.isCheckingPose, s.heldBallReview == nil, s.targetMark == nil,
              s.reviewDescription?.contains("camera cut") == true else { throw StudioError("A review crossed a camera cut.") }
        print("Both entry points preserved the original trail and poses at 11.30 s. Independent checks, unequal issue times, clip changes, reviewed marks and cut invalidation passed.")
    }
}

// Check the reviewed/raw source switch and the exact history used for raw forecasts.
import AppKit
import AVFoundation

@main enum CheckRawSource {
    @MainActor static func main() async {
        NSApplication.shared.setActivationPolicy(.prohibited)
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    @MainActor private static func run() async throws {
        let dense = (0...60).map { BallObservation(time: Double($0) / 60, x: 0.5, y: 0.4) }
        let rows = dense.rawForecastInput(at: 1, sceneStart: 0, trackStart: 0.3)
        try require(rows.last?.time == 1 && (rows.first?.time ?? 0) >= 0.3 && rows.count >= 3)
        try require(zip(rows, rows.dropFirst()).allSatisfy { $1.time - $0.time >= 0.12 - 1e-6 })
        try require(dense.rawForecastInput(at: 1.11, sceneStart: 0, trackStart: 0).isEmpty)
        try require(dense.rawForecastInput(at: 1, sceneStart: 0, trackStart: 0.85).isEmpty)
        try require(dense.rawForecastInput(at: 1, sceneStart: 0.85, trackStart: 0).isEmpty)
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass an app bundle and the Korda movie.") }
        let resources = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let movie = URL(fileURLWithPath: CommandLine.arguments[2])
        let asset = AVURLAsset(url: movie)
        let duration = try await asset.load(.duration).seconds
        let reviewed = (0...50).map { BallObservation(time: Double($0) / 10, x: 0.01, y: 0.02) }
        let file = TrackFile(schema: 1, title: "Review switch check", source: "QA", movieFile: movie.lastPathComponent,
                             width: 1920, height: 1080, startTime: 2, duration: duration,
                             observations: reviewed, cuts: [1.999], observationSource: "Test marks")
        let fakeFoot = PlayerPoint(x: 0.03, y: 0.04)
        let feet = PlayerTrack(schema: 1, observations: reviewed.map { PlayerPair(t: $0.time, near: fakeFoot, far: fakeFoot) },
                               cuts: [1.999])
        let studio = Studio(resources: resources)
        studio.select(Clip(url: movie, track: file, origin: "QA", playerTrack: feet))
        try await wait(studio) { studio.ready && !studio.isSeeking && abs(studio.time - 2) < 0.05 }
        try require(studio.history.allSatisfy { $0.x == 0.01 && $0.time >= 1.999 })
        studio.setUseReviewedMarks(false)
        try require(studio.history.isEmpty && studio.frozen == nil && !studio.canMarkBall && studio.usesRawBall)
        try await wait(studio) { studio.finishedScans(at: studio.time) }
        let positions = stride(from: 1.0, through: 4.5, by: 0.05)
        guard let t = positions.first(where: { time in
            studio.update(at: time)
            return !studio.points.isEmpty && !studio.drawnPlayers.near.isEmpty
        }) else { throw StudioError("Could not exercise a genuine Korda ball and player track.") }
        try await settle(studio, at: t)
        let ball = studio.history, path = studio.points, people = studio.drawnPlayers
        let sourceTime = studio.time
        let sourcePose = studio.predictedPose
        try require(ball.count >= 3 && !ball.contains(where: { $0.x == 0.01 }))
        guard let first = people.near.first, first.x != fakeFoot.x, !studio.rawBallTrail(at: t).isEmpty else {
            throw StudioError("Expected measured player and ball tracks at the comparison time.")
        }
        studio.hold()
        studio.setTracking(false)
        try require(studio.history.isEmpty && studio.frozen == nil && studio.drawnPlayers == people)
        studio.setTracking(true)
        try require(studio.history == ball && studio.points == path)
        studio.setUseReviewedMarks(true)
        try require(studio.history.last?.x == 0.01 && studio.canMarkBall)
        studio.setUseReviewedMarks(false)
        studio.setUseReviewedMarks(true)
        try await Task.sleep(for: .milliseconds(250))
        try require(studio.history.last?.x == 0.01 && studio.frozen == nil)
        let plain = Clip(url: movie, track: nil, origin: "Imported")
        studio.select(plain)
        try await settle(studio, at: t)
        guard studio.time == sourceTime else { throw StudioError("The two imports reached different movie times.") }
        guard studio.history == ball else { throw StudioError("Bare movie ball history differs at \(t) s.") }
        guard studio.points == path else { throw StudioError("Bare movie ball forecast differs at \(t) s.") }
        guard studio.drawnPlayers == people else { throw StudioError("Bare movie player trails differ at \(t) s.") }
        guard studio.predictedPose == sourcePose else { throw StudioError("Bare movie pose forecast differs at \(t) s.") }
        print("Both imports paused at \(sourceTime) s with identical history, ball forecast, player trails and pose forecast.")
        try require(studio.lead == 3 && studio.showsTimedBallTrail && studio.figureMode == .predicted && studio.showPlayerPoses)
        studio.lead = 0.5
        studio.hold()
        guard let target = studio.targetTime else { throw StudioError("Missing held forecast on the raw clip.") }
        studio.viewTargetFrame()
        try await wait(studio) { !studio.isSeeking && studio.time >= target - 1e-6 }
        try require(studio.time - target < studio.frameDuration + 1e-6 && studio.targetMark == nil)
        studio.hold()
        studio.seek(t)
        try await wait(studio) { !studio.isSeeking && studio.canCheckBallTrail }
        studio.checkBallTrail()
        try await wait(studio) { !studio.isSeeking && (studio.heldBallReview?.distances.count ?? 0) > 0 }
        guard let rawReview = studio.heldBallReview, let pin = studio.frozen, pin.point.horizon == 3,
              studio.time >= pin.at + 3 - 1e-6, studio.targetMark == nil, studio.comparison == nil,
              studio.usesRawBall, !rawReview.observed.contains(where: { $0.point == CGPoint(x: 19.2, y: 21.6) })
        else { throw StudioError("A raw ball trail check used a saved mark or scored its detector as ground truth.") }
        print("At +3 s the bare import compared \(rawReview.distances.count) later detections with its original trail and kept the reviewed endpoint unscored.")
        studio.seek(0)
        try await wait(studio) { !studio.isSeeking && studio.time == 0 && studio.finishedScans(at: 0) }
        guard studio.points.isEmpty, studio.missingBallForecastReason?.contains("one second") == true,
              let next = studio.nextTrackableBallTime, next > 0, next + 3 <= studio.duration else {
            throw StudioError("An empty opening should explain the missing history and offer a later tracked frame.")
        }
        studio.goToNextTrackableBall()
        try await wait(studio) { !studio.isSeeking && studio.time >= next - 0.00001 && studio.ballTrail.last?.horizon == 3 }
        guard let at = studio.issuedCutoff, abs(at - studio.time) < 0.00001, studio.history.allSatisfy({ $0.time <= at }) else {
            throw StudioError("The tracked-frame shortcut showed a forecast from a different time.")
        }
        studio.openShotDemo()
        try await wait(studio) { studio.ready && !studio.isSeeking && abs(studio.time - 8.3) < 1e-4 && studio.finishedScans(at: 8.3) }
        guard studio.showsTimedBallTrail, studio.ballTrail.last?.horizon == 3,
              studio.figureMode == .predicted, studio.poseLead == 3, studio.showPlayerPoses else {
            throw StudioError("The opening demo needs the ball trail and player figures at three seconds.")
        }
        guard let cutoff = studio.issuedCutoff else { throw StudioError("Missing Shot Demo issue time.") }
        let start = studio.time, rally = studio.ballTrail
        studio.setBallView(.shot)
        guard let firstFlight = studio.flight(for: studio.method), let landing = firstFlight.landing,
              let target = studio.targetTime, let shotPoint = studio.point,
              studio.ballView == .shot, studio.lead == 3, studio.time == start, studio.issuedCutoff == cutoff,
              abs(target - (cutoff + firstFlight.duration - firstFlight.age)) < 1e-7,
              shotPoint.x == landing.x, shotPoint.y == landing.y, studio.ballViewExplanation.contains("near half") else {
            throw StudioError("This shot should identify the bounce on the near half and retain the source frame.")
        }
        studio.hold()
        studio.setBallView(.rally)
        guard studio.ballView == .shot, studio.frozen?.point == shotPoint else {
            throw StudioError("Changing views must never relabel a held first bounce.")
        }
        studio.viewTargetFrame()
        try await wait(studio) { !studio.isSeeking && studio.time >= target && studio.time < target + studio.frameDuration + 1e-6 }
        guard studio.frozen?.point == shotPoint, !studio.isCombinedReview, studio.flight(for: studio.method)?.landing == landing else {
            throw StudioError("Jumping to the bounce must preserve the original landing and stay separate from the rally.")
        }
        studio.hold()
        studio.seek(start)
        try await wait(studio) { !studio.isSeeking && studio.issuedCutoff == cutoff }
        studio.setBallView(.rally)
        guard studio.time == start, studio.ballTrail == rally, studio.targetTime == cutoff + 3 else {
            throw StudioError("Returning to Next 3 s must restore the original rally forecast.")
        }
        studio.openShotDemo(firstBounce: true)
        try await wait(studio) { studio.ready && !studio.isSeeking && abs(studio.time - 8.3) < 1e-4 && studio.finishedScans(at: 8.3) }
        guard let flight = studio.flight(for: .transformer), let bounce = flight.landing,
              let clip = studio.clip, let layout = clip.court,
              let projection = CourtProjection(layout, aspect: studio.size.width / studio.size.height),
              let ground = projection.court(SIMD2(bounce.x, bounce.y), height: 0),
              (0...1).contains(bounce.x), (0...1).contains(bounce.y),
              abs(ground.x) < 10, abs(ground.y) < 18,
              !studio.useReviewedMarks, !studio.showForecastEndpoint, studio.courtAligned else {
            throw StudioError("The Shot Demo needs a visible court-projected curve and raw marks.")
        }
        if FileManager.default.fileExists(atPath: resources.appendingPathComponent("LocalStudy/VideoBallHeatmap.mlmodelc").path) {
            // Independent approximate contact from the unmarked frames around 8.73 s. Keep the
            // tolerance wider than the blur and the single-assessor marking uncertainty.
            let error = hypot(bounce.x * studio.size.width - 678, bounce.y * studio.size.height - 655)
            guard error < 45, abs(studio.time + flight.duration - flight.age - 8.73) < 0.12 else {
                throw StudioError("The selected demo no longer shows the reviewed near-side bounce.")
            }
        }
        try await wait(studio) { studio.measuredPausedPose && !studio.computingPlayerPose }
        guard studio.showPlayerPoses, let pose = studio.playerPoseFrame(at: studio.time),
              pose.t <= studio.time, let near = pose.nearPose, let far = pose.farPose,
              [near, far].allSatisfy({ $0.joints.count >= 6 && $0.joints.values.allSatisfy(\.inFrame) }) else {
            throw StudioError("The Shot Demo needs two current stick figures from the video.")
        }
        if studio.hasPoseModel {
            try await wait(studio) { !studio.computingPlayerPose }
            try require(studio.poseLead == 3)
            for lead in PlayerPoseTransformer.horizons {
                studio.poseLead = lead
                guard let forecast = studio.predictedPose, forecast.nearPose != nil, forecast.farPose != nil,
                      abs(forecast.t - pose.t - lead) < 1e-6 else {
                    throw StudioError("The shot demo needs two predicted figures at +\(lead) s.")
                }
                for (path, foot) in [(studio.livePlayers.near, forecast.near), (studio.livePlayers.far, forecast.far)] {
                    guard let mark = path.first(where: { $0.horizon == lead }), let foot,
                          mark.x == foot.x, mark.y == foot.y else {
                        throw StudioError("The foot trail and displayed stick figure need the same +\(lead) s position.")
                    }
                }
            }
            studio.poseLead = 3
            guard let saved = studio.predictedPose else { throw StudioError("Missing three-second pose.") }
            // A prepared forecast for this paused source frame cannot appear on an
            // earlier source frame, even when both frames belong to the same camera shot.
            if let earlier = studio.predictedPose(at: pose.t - studio.frameDuration) {
                try require(earlier.t - studio.poseLead <= pose.t - studio.frameDuration + 1e-6)
                try require(earlier != saved)
            }
            studio.checkPose()
            try await wait(studio) { studio.checkedVideoPose != nil && !studio.isSeeking }
            guard studio.isCheckingPose, studio.predictedPose == saved,
                  let later = studio.checkedVideoPose, later.t >= saved.t - 0.00002,
                  later.t - saved.t <= studio.frameDuration + 0.00002,
                  later.nearPose != nil || later.farPose != nil else {
                throw StudioError("The target comparison must keep the original pose forecast over the later video frame.")
            }
            studio.returnToPose()
            try await wait(studio) { !studio.isCheckingPose && !studio.isSeeking && abs(studio.time - pose.t) < 0.00002 }
            print("Both players had predictions at all three leads. Checking the target kept the original forecast and measured the displayed video frame.")
        }
        studio.setPlayerPoses(false)
        try require(!studio.showPlayerPoses && studio.showPlayers)
        print("Raw-only input matched a bare MP4. The Shot Demo opens with three-second ball and player forecasts. Show First Bounce reproduces the court-projected arc. Player trails and poses can be toggled independently.")
    }

    // update(at:) changes the model clock without moving the movie. The two imports
    // open at different times. Seek both after scanning so paused Vision sees the
    // same pixels and the same prior, then wait for placement of the player trails.
    @MainActor private static func settle(_ studio: Studio, at time: Double) async throws {
        try await wait(studio) { studio.ready && !studio.isSeeking && studio.finishedScans(at: time) }
        studio.seek(time)
        try await wait(studio) {
            !studio.isSeeking && abs(studio.time - time) < 1e-6 && studio.measuredPausedPose &&
            !studio.computingPlayerPose && (!studio.hasPoseModel || studio.predictedPose != nil)
        }
    }

    private static func require(_ condition: @autoclosure () -> Bool, line: Int = #line) throws {
        guard condition() else { throw StudioError("Source check failed at line \(line).") }
    }

    @MainActor private static func wait(_ studio: Studio, line: Int = #line, until condition: () -> Bool) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(90))
        while !condition() {
            if let issue = studio.error ?? studio.scanIssue ?? studio.poseIssue { throw StudioError(issue) }
            if ContinuousClock.now >= end { throw StudioError("Timed out at source check line \(line), movie \(studio.clip?.title ?? "?"), time \(studio.time), scanning \(studio.scanning), pose work \(studio.computingPlayerPose), ball outputs \(studio.points.count).") }
            try await Task.sleep(for: .milliseconds(30))
        }
    }
}

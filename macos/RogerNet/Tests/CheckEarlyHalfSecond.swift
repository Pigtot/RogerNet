// Verify early half-second forecasts on a bare broadcast import and isolate them from three-second and bounce views.
import AppKit
import AVFoundation

@main @MainActor enum CheckEarlyHalfSecond {
    static func require(_ ok: Bool, _ message: String) throws {
        if !ok { throw StudioError(message) }
    }

    static func wait(_ studio: Studio, _ label: String, _ done: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(90))
        while !done() {
            if let e = studio.error ?? studio.scanIssue { throw StudioError(e) }
            if ContinuousClock.now > deadline { throw StudioError("Timed out at \(label), movie \(studio.time), rows \(studio.history.count), points \(studio.points.count).") }
            try await Task.sleep(for: .milliseconds(25))
        }
    }

    static func run() async throws {
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)
        guard CommandLine.arguments.count == 2 else { throw StudioError("Pass the local .app with bundled study footage.") }
        let res = URL(fileURLWithPath:CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let clip = res.appendingPathComponent("LocalStudy/nrqXOFp1xJM-p2.mp4")
        let s = Studio(resources:res, rememberWorkspace:false)
        let issue = 28.0/30.0
        s.select(Clip(url:clip,track:nil,origin:"Imported"), openingAt:issue)
        try await wait(s,"bare import") {
            s.ready && !s.isSeeking && s.finishedScans(at:issue) && abs(s.time-issue) < 1e-6 && s.hasEarlyHalfPoint
        }
        try require(s.usesRawBall && !s.hasReviewedMarks && s.lead == 3 && s.point == nil &&
                    s.ballTrail.isEmpty && s.flight(for:.transformer) == nil && !s.canCheckTogether,
                    "Opening with three seconds selected showed an early half-second point or flight.")
        s.setBallView(.shot)
        try require(s.point == nil && s.ballTrail.isEmpty && s.flight(for:.transformer) == nil,
                    "A single early endpoint was turned into a first bounce.")
        s.showEarlyBallPosition()
        guard let early = s.point, let at = s.issuedCutoff else { throw StudioError("Could not show the early position.") }
        try require(s.lead == 0.5 && abs(at-issue)<1e-6 && s.showsTimedBallTrail &&
                    s.movieBallPath(for:.transformer)==[early] && s.ballViewExplanation.contains("yellow square") &&
                    s.canCheckBallTrail == false, "Changing the lead moved time, invented a path or exposed a three-second review.")

        let long = try BallForecaster(modelURL:res.appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL:res.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine = ModelComparisonEngine(models:[.transformer:long],specialist:half)
        let history = s.history
        let worker = try await engine.compare(at:at, observations:history, sceneStart:0, methods:[.transformer], allowEarlyHalf:true)
        try require(worker[.transformer] == [early], "Background worker differed from the paused forecast.")
        let originalRows = BallForecaster.earlyHalfRows(at:at, observations:history, sceneStart:0)
        let poison = [BallObservation(time:-0.01,x:1,y:0), BallObservation(time:at.nextUp,x:0,y:1)]
        let changed = ([poison[0]] + history + [poison[1]])
        try require(originalRows != nil && originalRows == BallForecaster.earlyHalfRows(at:at, observations:changed,sceneStart:0),
                    "A future or pre-cut position altered the early model input.")
        try require(BallForecaster.earlyHalfRows(at:at,observations:history,sceneStart:at-0.2) == nil &&
                    BallForecaster.earlyHalfRows(at:at+0.2,observations:history,sceneStart:0.20) == nil &&
                    BallForecaster.earlyHalfRows(at:at,observations:Array(history.suffix(2)),sceneStart:0) == nil,
                    "Accepted a camera change, stale ball, or too little history.")
        let regular = try await engine.compare(at:at,observations:history,sceneStart:0,methods:[.transformer])
        try require(regular[.transformer]?.isEmpty == true, "A workflow that did not request early inference changed.")

        s.hold()
        s.viewTargetFrame()
        try await wait(s,"held target") { !s.isSeeking && s.time >= at+0.5-0.00001 }
        try require(s.frozen?.point == early && s.movieBallPath(for:.transformer)==[early] &&
                    s.flight(for:.transformer)==nil && s.targetMark==nil, "Holding the early prediction replaced it or scored an automatic detection.")
        let targetTime = s.time
        s.hold()
        s.seek(issue)
        try await wait(s,"replay") { !s.isSeeking && abs(s.time-issue)<1e-6 && s.point == early }
        s.setComparison(true)
        try await wait(s,"comparison") { !s.hasEarlyHalfPoint && s.points.isEmpty }
        s.setComparison(false)
        s.selectMethod(.gru)
        try require(!s.hasEarlyHalfPoint && s.point==nil,"GRU received a Transformer output.")
        s.selectMethod(.pinn)
        try require(!s.hasEarlyHalfPoint && s.point==nil,"PINN received a Transformer output.")
        s.selectMethod(.transformer)
        s.seek(1.1)
        try await wait(s,"normal window") { !s.isSeeking && s.points.count == 7 }
        try require(!s.hasEarlyHalfPoint,"An ordinary window was identified as an early forecast.")
        s.lead=3
        try require(s.point?.horizon==3 && s.ballTrail.count>3,"The normal three-second forecast did not return.")

        // Read the reviewed copy only after recording and holding the actual bare-import forecast.
        let reference=try JSONDecoder().decode(TrackFile.self,from:Data(contentsOf:clip.deletingPathExtension().appendingPathExtension("roger.json")))
        guard let mark = reference.observations.filter({$0.isVisible && abs($0.time-at-0.5)<=0.06})
                .min(by:{abs($0.time-at-0.5)<abs($1.time-at-0.5)}), let x=mark.x, let y=mark.y else { throw StudioError("Missing scoring mark.") }
        // The public action opens the same footage and lead regardless of the previous model.
        s.selectMethod(.gru)
        try require(s.hasEarlyBallDemo, "Local example is missing.")
        s.openEarlyBallDemo()
        try await wait(s,"menu demo") { s.ready && !s.isSeeking && abs(s.time-issue)<1e-6 && s.finishedScans(at:issue) && s.issuedCutoff==s.time && s.hasEarlyHalfPoint && s.point != nil }
        try require(s.clip?.url.standardizedFileURL==clip.standardizedFileURL && s.method == .transformer && s.inspectorSubject == .ball && s.showsTimedBallTrail &&
                    !s.useReviewedMarks && s.lead == 0.5 && abs(s.time-issue)<1e-6 && s.point==early,
                    "Demo path \(s.clip?.url.path ?? "none") vs \(clip.path), method \(s.method), inspector \(s.inspectorSubject), trail \(s.showsTimedBallTrail), reviewed \(s.useReviewedMarks), lead \(s.lead), t \(s.time), xy \(String(describing:s.point)) vs \(early).")
        let miss=hypot((early.x-x)*s.size.width,(early.y-y)*s.size.height)
        try require(!app.isActive && !app.windows.contains(where:{$0.isVisible}),"Process activated or opened a window.")
        let result: [String:Any]=["issue_s":at,"target_video_s":targetTime,"review_mark_s":mark.time,"miss_px":miss,
            "early_layers":["half-second endpoint"],"ordinary_horizons":BallForecaster.forecastHorizons.count,"menu_demo_matched_bare_import":true,"worker_matched":true,
            "held_raw_target_unscored":true,"visible_windows":0]
        try FileHandle.standardOutput.write(contentsOf:JSONSerialization.data(withJSONObject:result,options:[.prettyPrinted,.sortedKeys]))
    }
    static func main() async {
        do { try await run() } catch {
            FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8))
            exit(EXIT_FAILURE)
        }
    }
}

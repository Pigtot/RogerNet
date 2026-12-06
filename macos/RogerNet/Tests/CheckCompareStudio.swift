// Exercise the real Studio's three-model paths, pinned measurements, frame stepping and stale work.
import AppKit
import AVFoundation
import Foundation
import SwiftUI

@main @MainActor enum CheckCompareStudio {
    private static let methods: [BallMethod] = [.transformer, .gru, .pinn]

    static func main() async throws {
        guard CommandLine.arguments.count == 3 else {
            throw StudioError("Pass a built local or public RogerNet.app and the prepared match library folder.")
        }
        let application = NSApplication.shared
        application.setActivationPolicy(.accessory)
        application.finishLaunching()
        let resources = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let library = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
        let studio = Studio(resources: resources, rememberWorkspace: false)
        if studio.clips.isEmpty { studio.open(urls: [library], folder: true) }
        guard studio.availableMethods == methods, studio.usesSpecialist,
              let rally = studio.clips.first(where: { $0.url.lastPathComponent == "FZVowjaH2Aw.mp4" }),
              let cut = studio.clips.first(where: { $0.track?.cuts.count ?? 0 > 0 }),
              let track = rally.track else { throw StudioError("Expected three models, the half-second specialist and two marked ATP clips.") }

        // Give AVPlayer a real playback surface, including in the command-line test.
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 480, height: 270),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        let view = NSView(frame: window.contentView!.bounds)
        view.wantsLayer = true
        view.layer = AVPlayerLayer(player: studio.player)
        window.contentView = view
        window.orderBack(nil)
        defer { window.orderOut(nil) }

        let references = try Dictionary(uniqueKeysWithValues: methods.map { kind in
            (kind, try BallForecaster(modelURL: resource(kind.resource!, in: resources)))
        })
        let specialist = try HalfSecondForecaster(modelURL: resource("HalfSecondForecast", in: resources))
        studio.select(rally)
        try await settled(studio, at: track.startTime)
        studio.setComparison(true)
        studio.lead = 5
        precondition(studio.showsTimedBallTrail)
        try await forecasts(studio, at: track.startTime)
        try checkPaths(studio, track: track, models: references, specialist: specialist)
        studio.togglePlayback()
        var lastCutoff = track.startTime
        for _ in 0..<3 {
            try await wait(studio, "next continuous comparison") {
                studio.isPlaying && (studio.issuedCutoff ?? -1) > lastCutoff + 0.035
            }
            lastCutoff = studio.issuedCutoff!
            try checkPaths(studio, track: track, models: references, specialist: specialist)
        }
        studio.pause()
        studio.seek(track.startTime)
        try await settled(studio, at: track.startTime)
        try await forecasts(studio, at: track.startTime)
        // A short live lead can open a three-second replay in one action. Its diagram
        // contains only observed post-issue timestamps in the original movie coordinates.
        studio.lead = 0.5
        guard studio.canCheckBallTrail, studio.ballReviewLead == 3 else { throw StudioError("No three-second replay from a valid forecast.") }
        let expected = studio.points.filter { $0.horizon <= 3 }
        studio.checkBallTrail()
        try await settled(studio, at: track.startTime + 3)
        guard let held = studio.frozen, held.at == track.startTime, held.ball.filter({ $0.horizon > 0 }) == expected,
              let review = studio.heldBallReview, let gap = review.meanDistance, gap > 0 else {
            throw StudioError("The reviewed trail does not retain the original forecast or compare later observations.")
        }
        let later = track.observations.filter { $0.isVisible && $0.time > held.at && $0.time <= held.at + 3 }
        guard review.observed.count == later.count, review.distances.count == later.count else {
            throw StudioError("The review counted the wrong video marks.")
        }
        for (dot, mark) in zip(review.observed, later) {
            guard dot.time == mark.time-held.at, dot.point.x == mark.x! * Double(track.width),
                  dot.point.y == mark.y! * Double(track.height) else { throw StudioError("A dot left its measured position.") }
        }
        if let path = ProcessInfo.processInfo.environment["ROGERNET_HELD_DIAGRAM"] {
            let view = HeldBallDiagram(review: review, model: studio.method, source: studio.observationsLabel)
                .padding(12).frame(width: 240).background(Color(nsColor: .windowBackgroundColor))
            let renderer = ImageRenderer(content: view)
            renderer.scale = 2
            guard let image = renderer.nsImage, let data = image.tiffRepresentation,
                  let png = NSBitmapImageRep(data: data)?.representation(using: .png, properties: [:])
            else { throw StudioError("Could not render the held diagram.") }
            try png.write(to: URL(fileURLWithPath: path))
        }
        print("Held \(studio.modelName) at \(held.at) to \(held.at + 3) s, \(later.count) measured positions, mean gap \(gap) px.")
        studio.seek(track.startTime + 1)
        try await settled(studio, at: track.startTime + 1)
        guard studio.heldBallReview?.observed.count == later.filter({ $0.time <= track.startTime + 1 }).count else {
            throw StudioError("Rewinding showed future marks.")
        }
        studio.hold()
        studio.seek(track.startTime)
        try await settled(studio, at: track.startTime)
        try await forecasts(studio, at: track.startTime)
        studio.lead = 1
        try checkPaths(studio, track: track, models: references, specialist: specialist)

        // This rally contains a manually reviewed point exactly one second after the opening.
        let paths = methods.map { studio.path(for: $0) }
        let target = track.startTime + studio.lead
        guard let mark = track.observations.first(where: { $0.time == target }),
              let x = mark.x, let y = mark.y else { throw StudioError("Missing the known target mark.") }
        studio.hold()
        guard studio.frozen?.at == track.startTime, studio.targetTime == target,
              paths.allSatisfy({ studio.miss(of: $0.last!) == nil }) else {
            throw StudioError("A comparison was issued from the wrong frame or revealed a mark early.")
        }
        func checkHeightMarks(through played: Double) throws {
            let start = max(track.startTime - 1, track.cuts.last(where: { $0 <= track.startTime }) ?? 0)
            let expected = track.observations.filter { $0.time >= start && $0.time <= min(played, target) }
            guard Array(studio.heightPlotMarks) == expected else {
                throw StudioError("The height plot lost a recorded mark or revealed one before playback reached it.")
            }
        }
        try checkHeightMarks(through: studio.time)
        studio.seek(target - 0.02)
        guard studio.heightPlotMarks.isEmpty else { throw StudioError("Height marks remained visible during a seek.") }
        try await settled(studio, at: target - 0.02)
        try checkHeightMarks(through: studio.time)
        guard paths.allSatisfy({ studio.miss(of: $0.last!) == nil }) else { throw StudioError("A mark appeared before its video time.") }
        studio.seek(target)
        try await settled(studio, at: target)
        try checkHeightMarks(through: studio.time)
        for (index, kind) in methods.enumerated() {
            let path = studio.path(for: kind)
            guard path == paths[index], let endpoint = path.last, let actualMiss = studio.miss(of: endpoint) else {
                throw StudioError("The pinned \(kind.rawValue) path or its observed miss was lost.")
            }
            let expectedMiss = hypot((endpoint.x - x) * Double(track.width), (endpoint.y - y) * Double(track.height))
            guard abs(actualMiss - expectedMiss) < 1e-6 else { throw StudioError("Incorrect \(kind.rawValue) miss in image pixels.") }
        }

        studio.hold()
        try await forecasts(studio, at: target)
        try await checkFrameControls(studio, at: target, movie: rally.url)

        // Switch clips while two kinds of asynchronous work from the first clip are pending.
        studio.update(at: studio.time + 0.012)
        studio.stepFrame(1)
        studio.select(cut)
        guard let cutTrack = cut.track, let edit = cutTrack.cuts.last,
              studio.frozen == nil && methods.allSatisfy({ studio.path(for: $0).isEmpty }) else {
            throw StudioError("Old paths survived the switch to a different clip.")
        }
        try await settled(studio, at: cutTrack.startTime)
        try await forecasts(studio, at: cutTrack.startTime)
        try checkPaths(studio, track: cutTrack, models: references, specialist: specialist)

        // Launch another supported forecast, then jump to the first moments after an edit.
        studio.update(at: studio.time + 0.01)
        studio.seek(edit + 0.05)
        try await settled(studio, at: edit + 0.05)
        try await Task.sleep(for: .milliseconds(200))
        guard studio.issuedCutoff == nil, studio.frozen == nil, studio.points.isEmpty,
              methods.allSatisfy({ studio.path(for: $0).isEmpty }) else { throw StudioError("A pre-cut forecast repopulated the new scene.") }

        studio.seek(cutTrack.startTime)
        try await forecasts(studio, at: cutTrack.startTime)
        studio.hold()
        guard studio.frozen != nil else { throw StudioError("The second clip could not pin a forecast.") }
        studio.seek(edit + 0.05)
        try await settled(studio, at: edit + 0.05)
        guard studio.frozen == nil, studio.comparison == nil,
              methods.allSatisfy({ studio.path(for: $0).isEmpty }) else { throw StudioError("A pin crossed a camera cut.") }
        studio.setComparison(false)
        guard !studio.comparingModels, studio.alternatives.isEmpty else { throw StudioError("Comparison paths remained after switching off.") }
        print("Studio matched all three direct predictors through five seconds during continuous playback, revealed three correct pinned pixel misses at the observed frame, followed true adjacent frames and rapid taps, and rejected stale clip and cut results.")
    }

    private static func resource(_ name: String, in folder: URL) throws -> URL {
        let choices = [folder.appendingPathComponent("LocalStudy"), folder].map { $0.appendingPathComponent(name + ".mlmodelc") }
        guard let url = choices.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else { throw StudioError("Missing " + name) }
        return url
    }

    private static func checkPaths(_ studio: Studio, track: TrackFile, models: [BallMethod: BallForecaster],
                                   specialist: HalfSecondForecaster) throws {
        guard let cutoff = studio.issuedCutoff else { throw StudioError("Missing forecast cutoff.") }
        let scene = track.cuts.last { $0 <= cutoff } ?? 0
        let last = track.observations.last { $0.time <= cutoff && $0.time >= max(scene, cutoff - 0.4) }
        var anchor: [ForecastPoint] = []
        if let x = last?.x, let y = last?.y {
            anchor = [ForecastPoint(horizon: 0, x: x, y: y)]
        }
        for kind in methods {
            var expected = try models[kind]!.predict(at: cutoff, observations: track.observations, sceneStart: scene)
            if kind == .transformer, let i = expected.firstIndex(where: { $0.horizon == 0.5 }),
               let half = try specialist.predict(at: cutoff, observations: track.observations, sceneStart: scene) {
                expected[i] = half
            }
            let trail = anchor + expected.filter { $0.horizon <= studio.lead }
            let shown = studio.path(for: kind)
            guard shown == trail, shown.map(\.horizon) == anchor.map(\.horizon) + Studio.leads.filter({ $0 <= studio.lead }) else {
                throw StudioError("Displayed \(kind.rawValue) trace disagrees with an independent forecast at \(cutoff) in \(track.title).")
            }
        }
    }

    private static func checkFrameControls(_ studio: Studio, at start: Double, movie: URL) async throws {
        // Use an independent compressed sample reader as the oracle for the native sample cursor.
        let asset = AVURLAsset(url: movie)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw StudioError("Missing video stream.") }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        guard reader.startReading() else { throw StudioError("Could not read video samples.") }
        var times = [Double]()
        while let sample = output.copyNextSampleBuffer() {
            // Compressed tracks also deliver empty boundary buffers without numeric PTS.
            // NaN would invalidate the ordering used to identify adjacent frames.
            guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
            let timing = try sample.sampleTimingInfos()
            times += timing.map(\.presentationTimeStamp).filter(\.isNumeric).map(\.seconds)
        }
        guard reader.status == .completed else { throw StudioError("Sample reader did not finish.") }
        times = Set(times).sorted()
        guard let index = times.firstIndex(where: { abs($0 - start) < 1e-7 }), index > 0, times.count > index + 4 else {
            throw StudioError("Expected the pinned target to coincide with an actual video frame.")
        }
        studio.stepFrame(-1)
        try await settled(studio, at: times[index - 1], stage: "previous sample")
        studio.stepFrame(1)
        try await settled(studio, at: times[index], stage: "next sample")
        for _ in 0..<4 { studio.stepFrame(1) }
        try await settled(studio, at: times[index + 4], stage: "four next samples, sequence " + String(describing: times[(index-1)...(index+4)]))
        for direction in [-1, -1, 1, -1] { studio.stepFrame(direction) }
        try await settled(studio, at: times[index + 2], stage: "mixed sample queue")
    }

    private static func settled(_ studio: Studio, at time: Double, stage: String = "seek") async throws {
        try await wait(studio, "\(stage) to \(time)") {
            studio.ready && !studio.isPlaying && !studio.isSeeking && studio.pausedFrame != nil &&
            abs(studio.time - time) < 1e-5 && abs(studio.player.currentTime().seconds - time) < 1e-5
        }
    }

    private static func forecasts(_ studio: Studio, at time: Double) async throws {
        try await wait(studio, "all three predictions at \(time)") {
            studio.comparingModels && abs((studio.issuedCutoff ?? -1) - time) < 1e-5 &&
            methods.allSatisfy { studio.path(for: $0).last?.horizon == studio.lead }
        }
    }

    private static func wait(_ studio: Studio, _ stage: String, until ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(12))
        while !ready() {
            if let issue = studio.error { throw StudioError(issue) }
            guard ContinuousClock.now < deadline else {
                throw StudioError("Timed out waiting for \(stage), clip \(studio.clip?.title ?? "?"), Studio \(studio.time), player \(studio.player.currentTime().seconds), cutoff \(String(describing: studio.issuedCutoff)), seeking \(studio.isSeeking).")
            }
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}

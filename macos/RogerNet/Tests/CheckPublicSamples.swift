// Exercise playback, model comparison and a held forecast with the two public match samples.
import AppKit
import AVFoundation
import Foundation
import SwiftUI

@main @MainActor enum CheckPublicSamples {
    static func wait(_ label: String, _ studio: Studio, until ready: () -> Bool) async throws {
        let limit = ContinuousClock.now.advanced(by: .seconds(15))
        while !ready() {
            if let issue = studio.error { throw StudioError(issue) }
            guard ContinuousClock.now < limit else { throw StudioError("Timed out at " + label) }
            try await Task.sleep(for: .milliseconds(15))
        }
    }

    // Known PTS in the two licensed movies exercise both sides of the requested horizon.
    static func checkReview(_ studio: Studio, clip: Clip, lead: Double, markTime: Double?) async throws {
        guard let track = clip.track else { throw StudioError("Missing review fixture.") }
        studio.select(clip)
        studio.lead = lead
        try await wait("review setup", studio) {
            studio.ready && !studio.isSeeking && studio.pausedFrame != nil &&
            abs(studio.time - track.startTime) < 0.001 &&
            studio.availableMethods.allSatisfy { studio.path(for: $0).last?.horizon == lead }
        }
        studio.hold()
        guard let held = studio.frozen, let target = studio.targetTime else { throw StudioError("Missing held paths.") }
        let expected = markTime.flatMap { t in track.observations.first { $0.isVisible && $0.time == t } }
        guard markTime == nil || expected != nil else { throw StudioError("This reviewed mark is missing from the fixture.") }
        // On an ordinary seek a mark earlier than the target cannot score early. A later mark
        // cannot score at the target either. All fixtures have no other eligible played mark.
        let before = min(markTime ?? target, target)
        studio.seek(before)
        guard studio.scoringMark == nil else { throw StudioError("An ordinary seek exposed a score in flight.") }
        try await wait("before scoring review", studio) {
            !studio.isSeeking && studio.pausedFrame != nil && abs(studio.time - before) < 0.001
        }
        guard studio.scoringMark == nil, !studio.reviewedWithoutMark else {
            throw StudioError("A source mark or its absence was disclosed before review.")
        }
        let previousTime = studio.time
        studio.reviewScoringFrame()
        guard studio.isSeeking, studio.time == previousTime, studio.displayedScoringMark == nil,
              !studio.reviewedWithoutMark, studio.miss(of: held.point) == nil, studio.heightPlotMarks.isEmpty
        else { throw StudioError("Review leaked its destination or result before the player arrived.") }
        let destination = markTime ?? min(studio.duration, target + Studio.scoringTolerance)
        try await wait("reviewed source frame", studio) {
            !studio.isSeeking && studio.pausedFrame != nil && abs(studio.time - destination) < 0.00001
        }
        guard studio.displayedScoringMark == expected, studio.scoringMark == expected,
              studio.reviewedWithoutMark == (markTime == nil), studio.frozen?.at == held.at else {
            throw StudioError("Review did not select the expected observed frame.")
        }
        var errors = [String]()
        if let mark = expected, let x = mark.x, let y = mark.y {
            let decoder = AVAssetImageGenerator(asset: AVURLAsset(url: clip.url))
            decoder.appliesPreferredTrackTransform = true
            decoder.maximumSize = CGSize(width: 1920, height: 1920)
            decoder.requestedTimeToleranceBefore = .zero
            decoder.requestedTimeToleranceAfter = .zero
            let pts = CMTime(value: Int64(ceil(mark.time * 1e9)), timescale: 1_000_000_000)
            let decoded = try await decoder.image(at: pts)
            guard abs(decoded.actualTime.seconds - mark.time) < 0.001,
                  let pixels = studio.pausedFrame?.dataProvider?.data,
                  let expectedPixels = decoded.image.dataProvider?.data, CFEqual(pixels, expectedPixels)
            else { throw StudioError("The paused movie image differs from the reviewed native source frame.") }
            guard studio.heightPlotMarks.contains(mark) else { throw StudioError("The chart clipped the scored mark.") }
            for method in studio.availableMethods {
                guard let path = held.alternatives[method], path == studio.path(for: method), let end = path.last,
                      let actual = studio.miss(of: end),
                      abs(actual - hypot((end.x - x) * studio.size.width, (end.y - y) * studio.size.height)) < 0.000001
                else { throw StudioError("The reviewed source mark and model error disagree.") }
                errors.append(String(format: "%@ %.0f px", method.rawValue, actual))
            }
        } else if studio.miss(of: held.point) != nil { throw StudioError("A missing mark produced an error value.") }
        // The research viewer also supports stepping to the first frame at or after
        // the target. Both navigation modes must keep the original predictions.
        studio.seek(target)
        try await wait("exact target", studio) {
            !studio.isSeeking && studio.pausedFrame != nil && abs(studio.time - target) < 0.001
        }
        guard studio.displayedScoringMark == nil, !studio.reviewedWithoutMark,
              studio.frozen?.at == held.at else { throw StudioError("Exact seek retained a review or lost the hold.") }
        studio.viewTargetFrame()
        try await wait("target video frame", studio) {
            !studio.isSeeking && studio.pausedFrameTime.map { $0 >= target - 0.00001 && $0 < target + studio.frameDuration + 0.00001 } == true
        }
        guard studio.frozen?.at == held.at else { throw StudioError("Frame navigation lost the hold.") }
        studio.seek(track.startTime)
        guard studio.displayedScoringMark == nil, !studio.reviewedWithoutMark else {
            throw StudioError("Ordinary seeking retained the explicit review.")
        }
        let outcome = errors.isEmpty ? "no visible mark" : errors.joined(separator: ", ")
        print(String(format: "Reviewed %.3f s in %@ (%@).", destination, clip.title, outcome))
    }

    static func main() async throws {
        guard (2...3).contains(CommandLine.arguments.count) else { throw StudioError("Pass the built RogerNet.app path and optional preview PNG.") }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let bundle = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let studio = Studio(resources: bundle, rememberWorkspace: false)
        let window = NSWindow(contentRect: NSRect(x: -3500, y: 100, width: 1280, height: 790),
                              styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        let host = NSHostingView(rootView: StudioView(studio: studio))
        window.contentView = host
        window.appearance = NSAppearance(named: .darkAqua)
        window.orderBack(nil)
        defer { window.orderOut(nil) }
        let methods: [BallMethod] = [.transformer, .gru, .pinn]
        guard Set(studio.clips.map { $0.url.lastPathComponent }) == Set(["vina.mp4", "djokovic.mp4"]),
              studio.availableMethods == methods, studio.usesSpecialist else {
            throw StudioError("Expected the two licensed clips and all four compiled model packages.")
        }
        for clip in studio.clips {
            guard let track = clip.track else { throw StudioError("Missing public ball observations.") }
            studio.select(clip)
            try await wait(clip.title, studio) {
                studio.ready && !studio.isSeeking && studio.pausedFrame != nil &&
                    abs(studio.time - track.startTime) < 0.001
            }
            studio.lead = 0.5
            studio.setComparison(true)
            try await wait("three forecasts", studio) {
                methods.allSatisfy { studio.path(for: $0).last?.horizon == 0.5 }
            }
            let paths = methods.map { studio.path(for: $0) }
            guard Set(paths.compactMap { $0.last?.x }).count > 1,
                  studio.history.allSatisfy({ $0.time <= studio.time }),
                  !studio.playerTrails.near.isEmpty else {
                throw StudioError("Expected distinct ball forecasts, past-only inputs and a visible player.")
            }
            if CommandLine.arguments.count == 3 && clip.url.lastPathComponent == "vina.mp4" {
                try await Task.sleep(for: .milliseconds(180))
                host.layoutSubtreeIfNeeded()
                host.displayIfNeeded()
                guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
                    throw StudioError("Could not capture the published sample viewer.")
                }
                host.cacheDisplay(in: host.bounds, to: bitmap)
                guard let png = bitmap.representation(using: .png, properties: [:]) else {
                    throw StudioError("Could not encode the public preview.")
                }
                try png.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
            }
            let start = studio.time
            studio.hold()
            guard let target = studio.targetTime, studio.frozen != nil else { throw StudioError("Hold failed.") }
            studio.seek(target)
            try await wait("target frame", studio) {
                !studio.isSeeking && abs(studio.time - target) < 0.001 && studio.pausedFrame != nil
            }
            guard methods.map({ studio.path(for: $0) }) == paths else {
                throw StudioError("A pinned prediction changed when the target frame arrived.")
            }
            studio.stepFrame(1)
            try await wait("next decoded frame", studio) { !studio.isSeeking && studio.time > target }
            guard studio.time > start else { throw StudioError("Playhead did not advance.") }
            print("Verified \(clip.title): three model paths, player forecast, hold, seek and frame step.")
        }
        guard let vina = studio.clips.first(where: { $0.url.lastPathComponent == "vina.mp4" }),
              let djokovic = studio.clips.first(where: { $0.url.lastPathComponent == "djokovic.mp4" }) else {
            throw StudioError("Missing the published review fixtures.")
        }
        try await checkReview(studio, clip: vina, lead: 1, markTime: 5.005)
        try await checkReview(studio, clip: djokovic, lead: 5, markTime: 6.339)
        try await checkReview(studio, clip: vina, lead: 0.5, markTime: nil)
    }
}

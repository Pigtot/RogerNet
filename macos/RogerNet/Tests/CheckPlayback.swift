// Run a built app's movie, seek, hold and model path end to end using its actual resources.
import AppKit
import AVFoundation

@main
enum CheckPlayback {
    @MainActor static func main() async throws {
        var args = CommandLine.arguments
        var rawCutoff: Double?
        if let option = args.firstIndex(of: "--raw-at") {
            guard option + 1 < args.count, let value = Double(args[option + 1]), value.isFinite, value >= 0
            else { throw StudioError("Pass a nonnegative movie time after --raw-at.") }
            rawCutoff = value
            args.removeSubrange(option...option + 1)
        }
        guard (2...4).contains(args.count) else {
            throw StudioError("Pass RogerNet.app, an optional match library folder and an optional unmarked movie with --raw-at SECONDS.")
        }
        _ = NSApplication.shared
        let bundleURL = URL(fileURLWithPath: args[1], isDirectory: true)
        // This check scores the first reviewed clip. Ignore the remembered workspace
        // and the raw-video demo that normally opens in a private build.
        let studio = Studio(resources: bundleURL.appendingPathComponent("Contents/Resources"),
                            rememberWorkspace: false)
        var rawURL: URL?
        for path in args.dropFirst(2) {
            let url = URL(fileURLWithPath: path)
            if try url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true {
                let imported = try Clip.library(in: url, origin: "Imported")
                if studio.clips.isEmpty, let next = imported.first {
                    studio.clips = imported
                    studio.select(next)
                }
            } else { rawURL = url }
        }
        guard rawCutoff == nil || rawURL != nil else { throw StudioError("--raw-at requires an unmarked movie.") }
        guard let first = studio.clips.first, let track = first.track else { throw StudioError("No sample clip.") }
        try await ready(studio)
        if FileManager.default.fileExists(atPath: bundleURL.appendingPathComponent("Contents/Resources/LocalStudy/LongForecast.mlmodelc").path),
           studio.method != .transformer { throw StudioError("The bundled match model did not load.") }

        // Use an actual visible target within the app's scoring tolerance. Keep the test
        // cutoff at least one second from a camera cut and leave room to play and seek.
        let lead = 3.0
        guard let target = track.observations.first(where: { mark in
            let t = mark.time + 0.015 - lead
            let start = track.cuts.last { $0 <= t } ?? 0
            return mark.isVisible && t - start > 1.1 && t < track.duration - 3.1 &&
                !track.cuts.contains(where: { $0 > t && $0 <= mark.time + 0.015 }) &&
                track.observations.recent(at: t, since: start).filter(\.isVisible).count >= 2
        }) else { throw StudioError("The sample needs a scored, three-second target to run this check.") }
        let origin = target.time + 0.015 - lead
        try await seek(studio, origin)
        guard studio.points.count == BallForecaster.forecastHorizons.count,
              studio.history.allSatisfy({ $0.time <= studio.time }) else { throw StudioError("Missing or noncausal forecast.") }
        let before = studio.points
        var video = AVPlayerItemVideoOutput(pixelBufferAttributes: [String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_32BGRA])
        guard var item = studio.player.currentItem else { throw StudioError("Missing the selected video item.") }
        item.add(video)
        var decodedTimes = Set<Double>()
        studio.togglePlayback()
        try await wait(studio, "one second of decoded footage") {
            if let active = studio.player.currentItem, active !== item {
                item.remove(video)
                item = active
                video = AVPlayerItemVideoOutput(pixelBufferAttributes: [String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_32BGRA])
                item.add(video)
            }
            let clock = studio.player.currentTime()
            if video.hasNewPixelBuffer(forItemTime: clock) {
                var stamp = CMTime.invalid
                if video.copyPixelBuffer(forItemTime: clock, itemTimeForDisplay: &stamp) != nil {
                    decodedTimes.insert(stamp.seconds)
                }
            }
            return studio.time >= origin + 1.05 && studio.isPlaying && decodedTimes.count > 4
        }
        studio.pause()
        item.remove(video)
        print("Verified \(decodedTimes.count) distinct decoded video frames as the real movie clock advanced.")
        guard studio.history.allSatisfy({ $0.time <= studio.time }), studio.points != before else {
            throw StudioError("Model forecasts did not advance with the movie.")
        }
        try await seek(studio, origin)
        studio.step(1)
        try await settled(studio, at: origin + 1)
        studio.step(-1)
        try await settled(studio, at: origin)
        guard studio.points == before else { throw StudioError("Seeking back changed a previous forecast.") }

        studio.lead = lead
        studio.hold()
        guard let held = studio.frozen?.point, let aim = studio.targetTime, studio.comparison == nil
        else { throw StudioError("The held forecast revealed its target before playback reached it.") }
        // Even one movie-clock tick before the target, an earlier nearby mark
        // cannot score an ordinary seek. At the target, allow only numeric roundoff.
        try await seek(studio, aim - 1.0 / 60000)
        guard studio.comparison == nil else { throw StudioError("Scored before the target tick.") }
        try await seek(studio, aim)
        guard studio.point == held, studio.comparison != nil else { throw StudioError("Cannot compare the held forecast to its mark.") }
        print("Played \(first.title), stepped ±1 s, repeated all seven forecasts, held +3 s and revealed the later mark using \(studio.modelName).")

        // Insert a documented test cut in a copy of the sample timeline. The same media
        // clock allows direct comparison just before and after the artificial transition.
        let cut = origin + 0.45
        let cutTrack = TrackFile(schema: track.schema, title: track.title, source: track.source,
                                 movieFile: track.movieFile, width: track.width, height: track.height,
                                 startTime: origin, duration: track.duration, observations: track.observations,
                                 cuts: (track.cuts + [cut]).sorted(), observationSource: track.observationSource)
        studio.select(Clip(url: first.url, track: cutTrack, origin: "Test cut"))
        guard studio.frozen == nil, studio.points.isEmpty, studio.history.isEmpty else {
            throw StudioError("Previous clip's predictions survived a selection change.")
        }
        try await ready(studio)
        try await seek(studio, origin)
        studio.hold()
        guard studio.frozen != nil else { throw StudioError("Could not arm the cut test.") }
        try await seek(studio, cut + 0.05)
        guard studio.frozen == nil, studio.points.isEmpty, studio.history.allSatisfy({ $0.time >= cut })
        else { throw StudioError("Forecast or observations leaked across a camera cut.") }

        // Queue two different selections before the first load can finish, checking that
        // stale AVFoundation completions cannot restore an older movie.
        let last = studio.clips.last!
        studio.select(first)
        studio.select(last)
        try await ready(studio)
        guard studio.clip?.id == last.id, let asset = studio.player.currentItem?.asset as? AVURLAsset,
              asset.url.standardizedFileURL == last.id else { throw StudioError("A stale selection replaced the active movie.") }
        print("Camera cuts, immediate reloads and selection changes cleared old forecasts.")

        // Exercise the native player + pose + ball paths on every supplied real replay.
        for clip in studio.clips {
            guard let review = clip.playerTrack, let ball = clip.track else { continue }
            let cameraCuts = (review.cuts + ball.cuts).sorted()
            let candidate = stride(from: 1.25, to: ball.duration - 3, by: 0.25).first { t in
                let sceneStart = cameraCuts.last { $0 <= t } ?? 0
                let trails = PlayerMotion.forecast(at: t, observations: review.observations, sceneStart: sceneStart)
                let lastFeet = review.observations.last { $0.t <= t && $0.t >= max(sceneStart, t - 0.4) }
                return lastFeet?.near != nil && lastFeet?.far != nil &&
                    trails.near.last?.horizon == 3 && trails.far.last?.horizon == 3 &&
                    BallForecaster.inputRows(at: t, observations: ball.observations, sceneStart: sceneStart) != nil
            }
            guard let time = candidate else { throw StudioError("No simultaneous player and ball prefix in \(clip.title).") }
            studio.select(clip)
            try await ready(studio)
            try await seek(studio, time)
            guard studio.drawnPlayers.near.first?.horizon == 0,
                  studio.drawnPlayers.far.first?.horizon == 0,
                  studio.drawnPlayers.near.last?.horizon == 3,
                  studio.drawnPlayers.far.last?.horizon == 3,
                  studio.ballTrail.last?.horizon == 3 else { throw StudioError("Missing an on-video forecast for \(clip.title).") }
            for method in studio.availableMethods {
                studio.selectMethod(method)
                guard studio.points.count == 7 else { throw StudioError("Incomplete \(method.rawValue) output for \(clip.title).") }
            }
            print("Both athletes and the ball forecast on \(clip.title) at \(time) s.")
        }

        if let rawURL {
            let raw = Clip(url: rawURL, track: nil, origin: "Imported")
            studio.select(raw)
            try await ready(studio)
            // A supplied cutoff tests exactly that piece of the raw video. Otherwise the
            // early scan probes the original fixed grid for a supported, past-only prefix.
            if let rawCutoff {
                guard rawCutoff < studio.duration else { throw StudioError("The raw cutoff is beyond the movie duration.") }
                try await seek(studio, rawCutoff)
            }
            try await wait(studio, "Vision analysis") { !studio.scanning }
            var cutoff: Double?
            let times = rawCutoff.map { [$0] } ?? Array(stride(from: 1.0, through: min(8, studio.duration - 0.2), by: 0.25))
            for t in times {
                try await seek(studio, t)
                if studio.points.count == 7, studio.history.filter(\.isVisible).count >= 2 {
                    cutoff = t
                    break
                }
            }
            guard let cutoff, studio.scanIssue == nil, studio.history.allSatisfy({ $0.time <= cutoff }) else {
                throw StudioError(studio.scanIssue ?? "Vision did not supply a supported model prefix on the supplied clip.")
            }
            studio.setTracking(false)
            guard studio.points.isEmpty, studio.history.isEmpty else { throw StudioError("Disabling estimates left stale predictions.") }
            print("Read an unmarked movie, found ball candidates, and produced all seven native forecasts at \(cutoff) s.")
        }
    }

    @MainActor private static func ready(_ studio: Studio) async throws {
        try await wait(studio, "AVPlayer readiness") {
            studio.ready && !studio.isSeeking && studio.player.currentItem?.status == .readyToPlay
        }
    }

    @MainActor private static func seek(_ studio: Studio, _ time: Double) async throws {
        studio.seek(time)
        try await settled(studio, at: time)
    }

    @MainActor private static func settled(_ studio: Studio, at time: Double) async throws {
        try await wait(studio, "an exact seek to \(time)") {
            !studio.isSeeking && abs(studio.time - time) < 0.001 &&
            abs(studio.player.currentTime().seconds - time) < 0.001
        }
    }

    @MainActor private static func wait(_ studio: Studio, _ operation: String, _ done: () -> Bool) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(12))
        while !done() {
            if let message = studio.error { throw StudioError(message) }
            guard ContinuousClock.now < end else { throw StudioError("Timed out waiting for \(operation), playhead \(studio.time).") }
            try await Task.sleep(for: .milliseconds(25))
        }
    }
}

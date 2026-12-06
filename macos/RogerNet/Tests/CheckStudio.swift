// Exercise every model, exact seek, frozen trails and timed playback on the local match library.
import AppKit
import Foundation
import AVFoundation

@main enum CheckStudio {
    @MainActor static func main() async throws {
        guard CommandLine.arguments.count == 3, let count = Int(CommandLine.arguments[2]) else {
            throw StudioError("Pass a built local app and the expected number of match clips.")
        }
        let application = NSApplication.shared
        application.setActivationPolicy(.accessory)
        application.finishLaunching()
        let bundle = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        let studio = Studio(resources: bundle.appendingPathComponent("Contents/Resources"))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 480, height: 270),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        let surface = AVPlayerLayer(player: studio.player)
        let view = NSView(frame: window.contentView!.bounds)
        view.layer = surface
        view.wantsLayer = true
        window.contentView = view
        window.orderBack(nil)
        defer { window.orderOut(nil) }
        let clips = studio.clips
        guard clips.count == count, Set(clips.map(\.id)).count == count,
              studio.availableMethods == [.transformer, .gru, .pinn], studio.usesSpecialist else {
            throw StudioError("Unexpected model selection or match count (\(studio.availableMethods), \(clips.count)).")
        }
        var latency = [BallMethod: [Double]]()
        for clip in clips {
            let trace = clip.playerTrack?.observations ?? []
            guard let track = clip.track, !trace.isEmpty, (19.9...30.2).contains(track.duration),
                  track.height >= 1080 else { throw StudioError("Missing HD movie, player track or duration for " + clip.title) }
            studio.select(clip)
            let start = track.startTime
            try await wait(studio, "initial movie and frame") { studio.ready && !studio.isSeeking && abs(studio.time - start) < 0.045 && studio.pausedFrame != nil }
            guard studio.drawnPlayers.near.last?.horizon == 3, studio.drawnPlayers.far.last?.horizon == 3,
                  studio.drawnPlayers.near.count >= 6, studio.drawnPlayers.far.count >= 6 else {
                throw StudioError("The opening time lacks two player forecasts: " + clip.title)
            }
            var paths: [[ForecastPoint]] = []
            for method in studio.availableMethods {
                studio.selectMethod(method)
                guard studio.points.count == 7, studio.ballTrail.last?.horizon == 3 else {
                    throw StudioError("\(method) lacks a three-second ball trail on \(clip.title).")
                }
                paths.append(studio.points)
                for i in 0..<24 {
                    let t = start + Double(i) / 120
                    let before = ContinuousClock.now
                    studio.update(at: t)
                    let d = before.duration(to: .now).components
                    latency[method, default: []].append(Double(d.seconds) * 1000 + Double(d.attoseconds) / 1e15)
                }
                studio.update(at: start)
            }
            guard paths[0] != paths[1], paths[1] != paths[2], paths[0] != paths[2] else {
                throw StudioError("Two model selections produced identical forecasts.")
            }
            studio.selectMethod(.transformer)
            studio.hold()
            let path = studio.ballTrail, people = studio.drawnPlayers
            studio.step(1)
            try await wait(studio, "step forward") { !studio.isSeeking && abs(studio.time - start - 1) < 0.045 }
            guard path == studio.ballTrail, people == studio.drawnPlayers else { throw StudioError("Hold changed a trail.") }
            studio.hold()
            studio.step(-1)
            try await wait(studio, "step back") { !studio.isSeeking && abs(studio.time - start) < 0.045 }
            studio.togglePlayback()
            try await wait(studio, "one second of playback") { studio.isPlaying && studio.time >= start + 1.0 }
            studio.pause()
            print("\(clip.title) — \(track.width)×\(track.height), \(String(format: "%.2f", track.duration)) s, all three models, both players, pinned trails, playback and ±1 s seek.")
        }
        for kind in studio.availableMethods {
            let ms = latency[kind]!.sorted()
            print("\(kind.rawValue) complete forecast update p50 \(String(format: "%.3f", ms[ms.count / 2])) ms, p95 \(String(format: "%.3f", ms[Int(Double(ms.count) * 0.95)])) ms (\(ms.count) samples).")
        }
    }

    @MainActor private static func wait(_ s: Studio, _ stage: String, until condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(12))
        while !condition() {
            if let error = s.error { throw StudioError(error) }
            if ContinuousClock.now >= deadline { throw StudioError("Timed out during \(stage) at \(s.time), AVPlayer=\(s.player.currentTime().seconds), playing=\(s.isPlaying), ready=\(s.ready), seeking=\(s.isSeeking), still=\(s.pausedFrame != nil), playerStatus=\(s.player.timeControlStatus.rawValue), rate=\(s.player.rate), itemStatus=\(s.player.currentItem?.status.rawValue ?? -1), wait=\(s.player.reasonForWaitingToPlay?.rawValue ?? "none"), buffered=\(s.player.currentItem?.loadedTimeRanges.description ?? "none") in \(s.clip?.title ?? "movie").") }
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}

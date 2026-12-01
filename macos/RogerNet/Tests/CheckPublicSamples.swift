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
    }
}

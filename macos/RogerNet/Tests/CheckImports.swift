// Exercise Finder's multi-file import and verify that all three public models load without sample media.
import AppKit
import Foundation

@main enum CheckImports {
    @MainActor static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass the public bundle and a prepared library.") }
        _ = NSApplication.shared
        let app = URL(fileURLWithPath: CommandLine.arguments[1])
        let folder = URL(fileURLWithPath: CommandLine.arguments[2])
        let studio = Studio(resources: app.appendingPathComponent("Contents/Resources"))
        guard studio.clips.isEmpty, studio.availableMethods == [.transformer, .gru, .pinn] else {
            throw StudioError("The public app must open with three selectable models and an empty library.")
        }
        guard let sample = try Clip.library(in: folder, origin: "Imported").first else {
            throw StudioError("The test needs a real local match movie.")
        }
        let stem = sample.url.deletingPathExtension()
        let ball = stem.appendingPathExtension("roger.json")
        let people = stem.appendingPathExtension("players.json")
        studio.open(urls: [people, sample.url, ball])
        try await ready(studio)
        for method in studio.availableMethods {
            studio.selectMethod(method)
            guard studio.points.count == 7,
                  studio.drawnPlayers.near.filter({ $0.horizon > 0 }).map(\.horizon) == PlayerMotion.horizons,
                  studio.drawnPlayers.far.filter({ $0.horizon > 0 }).map(\.horizon) == PlayerMotion.horizons else {
                throw StudioError("Missing a player or ball path after a Finder import.")
            }
        }
        studio.open(urls: [ball])
        try await ready(studio)
        guard studio.clips.count == 1, studio.clip?.playerTrack != nil else {
            throw StudioError("A separately opened ball track must retain its paired player observations.")
        }
        studio.forget(studio.clips[0])
        guard studio.clips.isEmpty, studio.clip == nil,
              FileManager.default.fileExists(atPath: sample.url.path) else {
            throw StudioError("Removing a library item must leave the original movie on disk.")
        }
        studio.open(urls: [folder], folder: true)
        try await ready(studio)
        guard studio.clips.count == 10, studio.clips.allSatisfy({ $0.playerTrack != nil }) else {
            throw StudioError("The folder import did not read all ten matches and player tracks.")
        }
        print("Public build passed empty launch, three-model Finder import, observation reimport, removal and ten-movie folder import.")
    }

    @MainActor private static func ready(_ studio: Studio) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(12))
        while !studio.ready || studio.isSeeking || studio.pausedFrame == nil {
            if let message = studio.error { throw StudioError(message) }
            guard ContinuousClock.now < deadline else { throw StudioError("Timed out opening the movie.") }
            try await Task.sleep(for: .milliseconds(20))
        }
    }
}

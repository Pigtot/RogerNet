// Save the issued three-second player figures and the later video measurements from the Shot Demo.
import AppKit
import CoreML
import CryptoKit
import Foundation

@main @MainActor enum ExportPoseExample {
    struct Frame: Codable {
        let seconds: Double
        let near, far: [String: [Double]]
        init(_ frame: PlayerPair) {
            seconds = frame.t
            func coordinates(_ pose: PlayerPose?) -> [String: [Double]] {
                Dictionary(uniqueKeysWithValues: (pose?.joints ?? [:]).map { name, point in
                    (name.rawValue, [point.x, point.y])
                })
            }
            near = coordinates(frame.nearPose)
            far = coordinates(frame.farPose)
        }
    }
    struct Example: Codable {
        let movie: String
        let movieSHA256, jointWeightsSHA256, placementSHA256: String
        let width, height: Double
        let observed, forecast, later: Frame
    }
    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }
    static func run() async throws {
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass a local .app and output JSON.") }
        NSApplication.shared.setActivationPolicy(.prohibited)
        let app = URL(fileURLWithPath: CommandLine.arguments[1])
        let resources = app.appendingPathComponent("Contents/Resources")
        let modelURL = resources.appendingPathComponent("LocalStudy/PlayerPoseForecast.mlmodelc")
        // The old and revised local models share the joint network. The learned change
        // in player location is stored separately in Core ML's creator metadata.
        let model = try MLModel(contentsOf: modelURL)
        let fields = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        guard let placement = fields?["foot_placement_v1"] else { throw StudioError("Missing local foot placement.") }
        let object = try JSONSerialization.jsonObject(with: Data(placement.utf8))
        let sortedPlacement = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        let weights = try Data(contentsOf: modelURL.appendingPathComponent("weights/weight.bin"))
        let studio = Studio(resources: resources, rememberWorkspace: false)
        studio.openShotDemo()
        studio.poseLead = 3
        try await wait(studio, "paused input") { !studio.scanning && studio.measuredPausedPose && !studio.computingPlayerPose }
        guard let movie = studio.clip?.url, !studio.useReviewedMarks,
              let observed = studio.playerPoseFrame(at: studio.time),
              let forecast = studio.predictedPose,
              abs(observed.t - 8.30) < 0.00001, abs(forecast.t - 11.30) < 0.00001 else {
            throw StudioError("Missing 8.30 s to 11.30 s raw demo forecast.")
        }
        studio.checkPose()
        try await wait(studio, "held target") { studio.checkedVideoPose != nil }
        guard let later = studio.checkedVideoPose, studio.predictedPose == forecast,
              abs(later.t - forecast.t) < 0.00001 else {
            throw StudioError("Cannot verify the held pose against this video frame.")
        }
        let example = Example(movie: movie.lastPathComponent, movieSHA256: digest(try Data(contentsOf: movie)),
                              jointWeightsSHA256: digest(weights), placementSHA256: digest(sortedPlacement),
                              width: studio.size.width, height: studio.size.height,
                              observed: Frame(observed), forecast: Frame(forecast), later: Frame(later))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(example).write(to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic)
    }
    static func wait(_ studio: Studio, _ phase: String, _ condition: () -> Bool) async throws {
        let end = ContinuousClock.now.advanced(by: .seconds(180))
        while !condition() {
            if let issue = studio.error ?? studio.scanIssue ?? studio.poseIssue { throw StudioError(issue) }
            if ContinuousClock.now > end {
                throw StudioError("Timed out waiting for \(phase) at \(studio.time) s. Scanning \(studio.scanning), " +
                                  "paused measurement \(studio.measuredPausedPose), computing \(studio.computingPlayerPose).")
            }
            try await Task.sleep(for: .milliseconds(30))
        }
    }
}

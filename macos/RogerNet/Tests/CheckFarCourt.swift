// Replay a frozen scanner's raw rows and measure the exact image at the independent joint-review PTS.
import AVFoundation
import CryptoKit
import Foundation

@main enum CheckFarCourt {
    struct Recording: Decodable {
        let movie, sha256: String
        let observations: [PlayerPair]
        let cuts: [Double]
    }
    // Import the locator only. No marked coordinate is available to the scanner or model.
    struct Review: Decodable {
        struct Movie: Decodable { let clip, sha256: String; let seconds: Double }
        let movies: [Movie]
    }
    struct Result: Codable {
        let modelRows, nearForecasts, farForecasts, pairedForecasts: Int
        let spot: PlayerPair
    }

    static func main() async throws {
        let a = CommandLine.arguments
        guard a.count == 6 else { throw CocoaError(.fileReadInvalidFileName) }
        let folders = a.dropFirst().map { URL(fileURLWithPath: $0) }
        let model = try PlayerPoseTransformer(modelURL: folders[2])
        let reference = try JSONDecoder().decode(Review.self, from: Data(contentsOf: folders[3]))
        try FileManager.default.createDirectory(at: folders[4], withIntermediateDirectories: true)
        for item in reference.movies {
            let name = item.clip + ".json", file = folders[0].appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: file.path) else { continue }
            let sample = try JSONDecoder().decode(Recording.self, from: Data(contentsOf: file))
            let movie = folders[1].appendingPathComponent(item.clip + ".mp4")
            let sha = SHA256.hash(data: try Data(contentsOf: movie, options: .mappedIfSafe)).map { String(format:"%02x",$0) }.joined()
            guard sample.sha256 == item.sha256, sha == item.sha256 else { throw CocoaError(.fileReadCorruptFile) }
            var n = 0, f = 0, both = 0, prefix: [PlayerPair] = []
            for row in sample.observations {
                prefix.append(row)
                let forecasts = try model.forecast(at: row.t, observations: prefix,
                                                   sceneStart: sample.cuts.last { $0 <= row.t } ?? 0)
                let near = forecasts.near.contains { $0.horizon == 3 }, far = forecasts.far.contains { $0.horizon == 3 }
                n += near ? 1 : 0
                f += far ? 1 : 0
                both += near && far ? 1 : 0
            }
            let asset = AVURLAsset(url: movie), generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero
            let frame = try await generator.image(at: CMTime(seconds: item.seconds + 0.001, preferredTimescale: 1_000_000))
            guard abs(frame.actualTime.seconds-item.seconds) < 0.0001 else { throw CocoaError(.fileReadCorruptFile) }
            let prior = sample.observations.last { $0.t <= item.seconds && $0.t >= (sample.cuts.last { $0 <= item.seconds } ?? 0) }
            let spot = try await PlayerMotionScanner.targetFrame(frame.image, at: item.seconds, prior: prior)
            let result = Result(modelRows: prefix.count, nearForecasts: n, farForecasts: f, pairedForecasts: both, spot: spot)
            try JSONEncoder().encode(result).write(to: folders[4].appendingPathComponent(name), options: .atomic)
        }
    }
}

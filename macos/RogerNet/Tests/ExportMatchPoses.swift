// Export two-player joint observations from native raw-movie scans, without reading annotations.
import AVFoundation
import CryptoKit
import Foundation

@main enum ExportMatchPoses {
    struct Recording: Encodable {
        let movie: String
        let sha256: String
        let width, height: Int
        let observations: [PlayerPair]
        let cuts: [Double]
    }

    static func main() async throws {
        let fullLength = CommandLine.arguments.contains("--full-length")
        let args = CommandLine.arguments.filter { $0 != "--full-length" }
        guard args.count == 4 else { throw CocoaError(.fileReadInvalidFileName) }
        let source = URL(fileURLWithPath: args[1], isDirectory: true)
        let output = URL(fileURLWithPath: args[2], isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let movies = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        for name in movies {
            let movie = source.appendingPathComponent(name + ".mp4")
            let out = output.appendingPathComponent(name + ".json")
            guard !FileManager.default.fileExists(atPath: out.path) else { continue }
            let asset = AVURLAsset(url: movie)
            guard let video = try await asset.loadTracks(withMediaType: .video).first else { throw BallScanError.noVideo }
            let size = try await video.load(.naturalSize)
            let transform = try await video.load(.preferredTransform)
            let rect = CGRect(origin: .zero, size: size).applying(transform).standardized
            let duration = try await asset.load(.duration).seconds
            let end = fullLength ? duration : min(20, duration)
            var memory: PlayerMotionScanner.Continuation?
            var rows: [PlayerPair] = [], cuts: [Double] = []
            for start in stride(from: 0.0, to: end, by: 5) {
                let chunk = try await PlayerMotionScanner.scanChunk(movieURL: movie, from: start, until: min(start + 5, end), continuing: memory)
                rows += chunk.track.observations.filter { $0.t >= start }
                cuts += chunk.track.cuts.filter { $0 >= start }
                memory = chunk.continuation
            }
            let sha = SHA256.hash(data: try Data(contentsOf: movie, options: .mappedIfSafe)).map { String(format: "%02x", $0) }.joined()
            let recording = Recording(movie: name, sha256: sha, width: Int(rect.width.rounded()), height: Int(rect.height.rounded()),
                                      observations: rows, cuts: cuts)
            try JSONEncoder().encode(recording).write(to: out, options: .atomic)
            print("\(name)  \(rows.count) frames  near \(rows.compactMap(\.nearPose).count)  far \(rows.compactMap(\.farPose).count)")
        }
    }
}

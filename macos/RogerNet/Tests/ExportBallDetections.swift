// Run the production ball detector on movie pixels, using Studio's chunk and warm-up policy.
import AVFoundation
import CryptoKit
import Foundation

@main enum ExportBallDetections {
    struct Result: Encodable {
        let movieFile: String
        let movieSHA256: String
        let executableSHA256: String
        let appearanceModelSHA256: String?
        let operatingSystem: String
        let width: Int
        let height: Int
        let duration: Double
        let chunkSeconds = 5.0
        let warmupSeconds = 1.0
        let observations: [BallObservation]
        let cuts: [Double]
        let trackStarts: [Double]
        let elapsedSeconds: Double
    }

    static func hash(_ url: URL) throws -> String {
        let stream = try FileHandle(forReadingFrom: url)
        defer { try? stream.close() }
        var digest = SHA256()
        while let data = try stream.read(upToCount: 1 << 20), !data.isEmpty { digest.update(data: data) }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func main() async throws {
        var args = CommandLine.arguments
        let alignment = !args.contains("--unaligned")
        args.removeAll { $0 == "--unaligned" }
        var heatmap: VideoBallHeatmapScanner?
        if let flag = args.firstIndex(of: "--heatmap") {
            guard flag+1 < args.count else { throw Failure(message: "Pass the trained video heatmap package after --heatmap.") }
            heatmap = VideoBallHeatmapScanner(modelURL: URL(fileURLWithPath: args[flag+1]), compensateCameraMotion: alignment)
            args.removeSubrange(flag...flag+1)
        }
        var ranker: BallAppearanceRanker?
        var rankerHash: String?
        if let flag = args.firstIndex(of: "--ranker") {
            guard flag+1 < args.count else { throw Failure(message: "Pass the trained BallRanker.json after --ranker.") }
            let url = URL(fileURLWithPath: args[flag+1])
            ranker = try BallAppearanceRanker.load(url)
            rankerHash = try hash(url)
            args.removeSubrange(flag...flag+1)
        }
        guard args.count >= 3 else { throw Failure(message: "Usage: scan MOVIE_OR_FOLDER OUTPUT_FOLDER [ADDITIONAL_MOVIE ...] [--ranker PATH]") }
        let first = URL(fileURLWithPath: args[1])
        let output = URL(fileURLWithPath: args[2], isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: first.path, isDirectory: &directory) else { throw Failure(message: "Input path does not exist.") }
        // A detector run never opens observation files, player tracks or cut annotations.
        let movies = directory.boolValue ? try FileManager.default.contentsOfDirectory(at: first, includingPropertiesForKeys: nil)
            .filter { ["mp4", "mov", "m4v"].contains($0.pathExtension.lowercased()) }.sorted { $0.path < $1.path } : [first]
        let inputs = movies + args.dropFirst(3).map { URL(fileURLWithPath: $0) }
        guard !inputs.isEmpty else { throw Failure(message: "No movies in the input folder.") }
        let executableHash = try hash(URL(fileURLWithPath: args[0]))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        for movie in inputs {
            let asset = AVURLAsset(url: movie, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Failure(message: "No video in " + movie.path) }
            let size = try await track.load(.naturalSize)
            let transform = try await track.load(.preferredTransform)
            let rect = CGRect(origin: .zero, size: size).applying(transform).standardized
            let duration = try await asset.load(.duration).seconds
            let begin = ContinuousClock.now
            var rows = [BallObservation](), cuts = [Double](), trackStarts = [Double]()
            for chunk in 0..<Int(ceil(duration / 5)) {
                let start = Double(chunk) * 5, warmup = max(0, start - 1), end = min(duration, start + 5)
                let result: BallScan
                if let heatmap {
                    guard let ranker else { throw Failure(message: "A video heatmap scan also needs --ranker.") }
                    result = try await heatmap.track(url:movie,from:warmup,duration:end-warmup,ranker:ranker)
                } else {
                    result = try await VisionBallScanner.scan(movieURL:movie,from:warmup,duration:end-warmup,appearanceModel:ranker)
                }
                let accepted = result.observations.filter { $0.time >= start && $0.time < end }
                rows += accepted
                cuts += result.cuts.filter { $0 >= start && $0 < end }
                trackStarts += result.trackStarts.filter { $0 >= start && $0 < end }
                // The tracker is reconstructed for each chunk, and its identity is local to that run.
                if let first = accepted.first { trackStarts.append(first.time) }
            }
            let elapsed = begin.duration(to: .now).components
            let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) * 1e-18
            let result = Result(movieFile: movie.lastPathComponent, movieSHA256: try hash(movie), executableSHA256: executableHash,
                                appearanceModelSHA256: rankerHash,
                                operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
                                width: Int(rect.width.rounded()), height: Int(rect.height.rounded()), duration: duration,
                                observations: rows, cuts: Set(cuts).sorted(), trackStarts: Set(trackStarts).sorted(),
                                elapsedSeconds: seconds)
            let target = output.appendingPathComponent(movie.deletingPathExtension().lastPathComponent + ".detections.json")
            try encoder.encode(result).write(to: target, options: .atomic)
            print("\(movie.lastPathComponent): \(rows.count) raw detections, \(result.cuts.count) cuts in \(String(format: "%.1f", seconds)) seconds.")
        }
    }

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }
}

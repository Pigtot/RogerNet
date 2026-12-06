// Measure the Core ML image detector on unmarked movie pixels and retain causal candidate streams for replay.
import AVFoundation
import CoreML
import CryptoKit
import Foundation

@main enum MeasureVideoHeatmap {
  struct Trace: Codable {
    let movieFile, movieSHA256, executableSHA256: String
    let width, height: Int
    let duration, elapsedSeconds: Double
    let chunks: [[HeatmapFrame]]
  }
  private static func digest(_ url: URL) throws -> String {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    var sha = SHA256()
    while let block = try file.read(upToCount: 1 << 20), !block.isEmpty { sha.update(data: block) }
    return sha.finalize().map { String(format: "%02x", $0) }.joined()
  }
  static func main() async throws {
    var args = CommandLine.arguments
    let rescue = args.contains("--rescue")
    args.removeAll { $0 == "--rescue" }
    var ranker: BallAppearanceRanker?
    if let flag = args.firstIndex(of: "--ranker"), flag + 1 < args.count {
      ranker = try BallAppearanceRanker.load(URL(fileURLWithPath: args[flag + 1]))
      args.removeSubrange(flag...flag + 1)
    }
    guard args.count >= 5 else { throw CocoaError(.fileReadInvalidFileName) }
    let modelURL = URL(fileURLWithPath: args[1])
    let folder = URL(fileURLWithPath: args[2], isDirectory: true)
    let units: MLComputeUnits
    switch args[3] {
    case "ane": units = .cpuAndNeuralEngine
    case "gpu": units = .cpuAndGPU
    case "all": units = .all
    default: throw CocoaError(.fileReadInvalidFileName)
    }
    let scanner = VideoBallHeatmapScanner(modelURL: modelURL, units: units)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    for movie in args.dropFirst(4).map({ URL(fileURLWithPath: $0) }) {
      let asset = AVURLAsset(
        url: movie, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
      let duration = try await asset.load(.duration).seconds
      guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw CocoaError(.fileReadCorruptFile)
      }
      let size = try await track.load(.naturalSize)
      let start = ContinuousClock.now
      var chunks: [[HeatmapFrame]] = []
      for i in 0..<Int(ceil(duration / 5)) {
        let lower = max(0, Double(5 * i) - 1)
        let upper = min(duration, Double(5 * i + 5))
        var frames: [HeatmapFrame] = []
        try await scanner.scan(
          url: movie, from: lower, duration: upper - lower, ranker: ranker, rescue: rescue
        ) { frames.append($0) }
        chunks.append(frames)
      }
      let elapsed = start.duration(to: .now).components
      let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
      let trace = Trace(
        movieFile: movie.lastPathComponent, movieSHA256: try digest(movie),
        executableSHA256: try digest(URL(fileURLWithPath: args[0])), width: Int(size.width),
        height: Int(size.height), duration: duration, elapsedSeconds: seconds, chunks: chunks)
      try JSONEncoder().encode(trace).write(
        to: folder.appendingPathComponent(
          movie.deletingPathExtension().lastPathComponent + ".peaks.json"), options: .atomic)
      print(
        movie.lastPathComponent, chunks.map(\.count).reduce(0, +), "frames including warmup in",
        seconds, "wall seconds for", duration, "movie seconds")
    }
  }
}

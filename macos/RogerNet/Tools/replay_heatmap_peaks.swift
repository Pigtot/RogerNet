// Reuse the causal native association on real model peaks, without reopening any marks or future frames.
import Foundation

@main enum ReplayHeatmapPeaks {
  struct Trace: Decodable {
    let movieFile, movieSHA256, executableSHA256: String
    let width, height: Int
    let duration, elapsedSeconds: Double
    let chunks: [[HeatmapFrame]]
  }
  struct Result: Encodable {
    let movieFile, movieSHA256, executableSHA256: String
    let width, height: Int
    let duration, elapsedSeconds: Double
    let chunkSeconds = 5.0, warmupSeconds = 1.0
    let observations: [BallObservation]
    let cuts, trackStarts: [Double]
  }
  static func main() throws {
    var args = CommandLine.arguments
    var mix: Double = 0
    if let flag = args.firstIndex(of: "--tree"), flag + 1 < args.count,
      let v = Double(args[flag + 1])
    {
      mix = v
      args.removeSubrange(flag...flag + 1)
    }
    guard args.count >= 5, let gain = Double(args[2]), let cutoff = Double(args[3]) else {
      throw CocoaError(.fileReadInvalidFileName)
    }
    let out = URL(fileURLWithPath: args[1], isDirectory: true)
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    for path in args.dropFirst(4) {
      let trace = try JSONDecoder().decode(
        Trace.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
      var rows = [BallObservation]()
      var cuts = [Double]()
      var starts = [Double]()
      for (index, frames) in trace.chunks.enumerated() {
        var tracker = RankedBallTracks()
        for frame in frames {
          let accepted = frame.time >= Double(index * 5) && frame.time < Double(index * 5 + 5)
          if frame.cut {
            tracker = RankedBallTracks()
            if accepted { cuts.append(frame.time) }
            continue
          }
          let scores = frame.peaks.map { peak in
            let weight = mix * (peak.treeScore ?? 0)
            let x = mix > 0 && (peak.treeScore ?? -10) > 0 ? peak.treeX ?? peak.x : peak.x
            let y = mix > 0 && (peak.treeScore ?? -10) > 0 ? peak.treeY ?? peak.y : peak.y
            return (point: SIMD2(x, y), logit: (peak.score - cutoff) * gain + weight)
          }
          guard
            let fix = tracker.observe(
              scores, at: frame.time, width: trace.width, height: trace.height), accepted
          else { continue }
          rows.append(.init(time: frame.time, x: fix.xy.x, y: fix.xy.y))
          if fix.starts { starts.append(frame.time) }
        }
      }
      let result = Result(
        movieFile: trace.movieFile, movieSHA256: trace.movieSHA256,
        executableSHA256: trace.executableSHA256, width: trace.width, height: trace.height,
        duration: trace.duration, elapsedSeconds: trace.elapsedSeconds, observations: rows,
        cuts: cuts, trackStarts: starts)
      let name = URL(fileURLWithPath: trace.movieFile).deletingPathExtension().lastPathComponent
      try JSONEncoder().encode(result).write(
        to: out.appendingPathComponent(name + ".detections.json"), options: .atomic)
    }
  }
}

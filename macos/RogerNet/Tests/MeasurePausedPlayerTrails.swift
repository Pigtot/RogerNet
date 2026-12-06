// Sample the actual Studio state on ten bare movie imports at fixed paused cutoffs with reviewed marks disabled.
import AppKit
import Foundation

@main @MainActor enum MeasurePausedPlayerTrails {
  struct Row: Encodable {
    let t: Double
    let nearFoot, farFoot, nearTarget, farTarget: [Double]?
    let nearJoints, farJoints: Int
    let timedBall: Bool
  }
  static func wait(_ reason: String, _ predicate: () -> Bool) async throws {
    let end = ContinuousClock.now.advanced(by: .seconds(60))
    while !predicate() {
      if ContinuousClock.now >= end { throw StudioError(reason) }
      try await Task.sleep(for: .milliseconds(12))
    }
  }
  static func main() async throws {
    NSApplication.shared.setActivationPolicy(.prohibited)
    let args = CommandLine.arguments
    guard args.count == 4 else {
      throw StudioError("Pass resources, private movie library and numeric output.")
    }
    let studio = Studio(resources: URL(fileURLWithPath: args[1]), rememberWorkspace: false)
    studio.setUseReviewedMarks(false)
    studio.setPlayers(true)
    studio.setPlayerPoses(true)
    studio.figureMode = .predicted
    studio.poseLead = 3
    studio.setBallView(.rally)
    var result = [String: [Row]]()
    let movies = try FileManager.default.contentsOfDirectory(
      at: URL(fileURLWithPath: args[2]), includingPropertiesForKeys: nil
    ).filter { $0.pathExtension == "mp4" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    for movie in movies {
      studio.select(Clip(url: movie, track: nil, origin: "Imported"), openingAt: 7)
      try await wait("Could not scan " + movie.lastPathComponent) {
        studio.ready && !studio.isSeeking && abs(studio.time - 7) < 1e-5
          && studio.finishedScans(at: 7)
      }
      guard !studio.useReviewedMarks, studio.usesRawBall,
        studio.availableMethods.contains(.transformer)
      else { throw StudioError("Source or model mismatch.") }
      studio.selectMethod(.transformer)
      var rows = [Row]()
      func xy(_ trail: [PlayerPrediction], _ h: Double) -> [Double]? {
        trail.first { $0.horizon == h }.map {
          [$0.x * studio.size.width, $0.y * studio.size.height]
        }
      }
      for tick in 84..<108 {
        let t = Double(tick) / 12
        studio.seek(t)
        try await wait("Seek did not produce the movie frame.") {
          !studio.isSeeking && abs(studio.time - t) < 0.00002 && studio.pausedFrame != nil
            && !studio.computingPlayerPose
        }
        let trails = studio.drawnPlayers
        let pose = studio.predictedPose
        rows.append(
          .init(
            t: studio.time, nearFoot: xy(trails.near, 0), farFoot: xy(trails.far, 0),
            nearTarget: xy(trails.near, 3), farTarget: xy(trails.far, 3),
            nearJoints: pose?.nearPose?.joints.count ?? 0,
            farJoints: pose?.farPose?.joints.count ?? 0,
            timedBall: studio.ballTrail.contains { $0.horizon == 3 }))
      }
      result[movie.deletingPathExtension().lastPathComponent] = rows
      try JSONEncoder().encode(result).write(to: URL(fileURLWithPath: args[3]), options: .atomic)
    }
    guard !NSApplication.shared.windows.contains(where: { $0.isVisible }) else {
      throw StudioError("A window became visible.")
    }
  }
}

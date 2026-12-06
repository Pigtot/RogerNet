// Compare a fixed court, an updated court, and a motion-compensated history at predeclared issue ticks.
import AVFoundation
import Foundation
import simd

@main enum ReplayCameraBounces {
  struct Request: Decodable {
    let movie, raw: String
    let court: CourtCorners
    let referenceTime: Double
    let ticks: [Int]
  }
  struct Raw: Decodable {
    let observations: [BallObservation]
    let cuts, trackStarts: [Double]
    let duration: Double
  }
  struct Issue: Encodable {
    let tick: Int
    var status = "no_history"
    var lastDetection, contact, x, y: Double?
  }
  struct Row: Encodable {
    let tick: Int
    let baseline, geometry, stabilized: Issue
    let cameraReady, historyReady: Bool
  }
  typealias F = CourtImageAlignment
  static func main() async throws {
    let args = CommandLine.arguments
    guard args.count == 4 else { throw CocoaError(.fileReadUnknown) }
    let base = URL(fileURLWithPath: args[1])
    let requests = try JSONDecoder().decode(
      [Request].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    let model = try BallForecaster(modelURL: base.appendingPathComponent("LongForecast.mlmodelc"))
    let half = try HalfSecondForecaster(
      modelURL: base.appendingPathComponent("HalfSecondForecast.mlmodelc"))
    var results = [String: [Row]]()
    for req in requests {
      let raw = try JSONDecoder().decode(
        Raw.self, from: Data(contentsOf: URL(fileURLWithPath: req.raw)))
      let url = URL(fileURLWithPath: req.movie)
      let reader = AVAssetImageGenerator(asset: AVURLAsset(url: url))
      reader.appliesPreferredTrackTransform = true
      reader.requestedTimeToleranceBefore = .zero
      reader.requestedTimeToleranceAfter = .zero
      func features(_ time: Double) async throws -> (Int64, [F.Landmark])? {
        let frame = try await reader.image(at: CMTime(seconds: time, preferredTimescale: 1_000_000))
        let actual = frame.actualTime.seconds
        // A timestamp rounded to six places can be 0.5 microseconds early.
        guard actual <= time + 0.000002, time - actual <= 0.076 else { return nil }
        return (Int64((actual * 1e6).rounded()), F.features(frame.image))
      }
      guard let (refPTS, ref) = try await features(req.referenceTime) else {
        throw CocoaError(.fileReadCorruptFile)
      }
      var cache = [Int64: simd_double3x3]()
      var failed = Set<Int64>()
      cache[refPTS] = matrix_identity_double3x3
      func warp(_ time: Double) async -> simd_double3x3? {
        let key = Int64((time * 1e6).rounded())
        if let h = cache[key] { return h }
        if failed.contains(key) { return nil }
        guard let (actual, b) = try? await features(time) else {
          failed.insert(key)
          return nil
        }
        if let h = cache[actual] {
          cache[key] = h
          return h
        }
        guard let result = F.estimate(ref, b, aspect: 16.0 / 9) else {
          failed.insert(key)
          return nil
        }
        cache[key] = result.transform
        cache[actual] = result.transform
        return result.transform
      }
      var starts = Set(raw.trackStarts + raw.cuts)
      var chunk = -1
      for row in raw.observations where Int(row.time / 5) != chunk {
        chunk = Int(row.time / 5)
        starts.insert(row.time)
      }
      let boundaries = starts.sorted()
      var rows = [Row]()
      for tick in req.ticks.sorted() {
        let t = Double(tick) / 12
        guard t >= req.referenceTime && t < raw.duration else {
          throw CocoaError(.fileReadCorruptFile)
        }
        let scene = raw.cuts.last { $0 <= t } ?? 0
        let start = max(scene, boundaries.last { $0 <= t } ?? scene)
        guard scene <= req.referenceTime else { throw CocoaError(.fileReadCorruptFile) }
        let past = Array(raw.observations.observed(since: start, through: t))
        func issue(
          _ physical: [BallObservation], _ sample: [BallObservation], _ layout: CourtCorners
        ) throws -> Issue {
          var row = Issue(tick: tick)
          guard sample.count >= 2 else { return row }
          var points = try model.predict(at: t, observations: sample, sceneStart: scene)
          if let i = points.firstIndex(where: { $0.horizon == 0.5 }),
            let guess = try half.predict(at: t, observations: sample, sceneStart: scene)
          {
            points[i] = guess
          }
          row.lastDetection = physical.last?.time
          guard !points.isEmpty, let projection = CourtProjection(layout, aspect: 16.0 / 9),
            let f = CourtFlight.fit(
              observations: physical, issued: points, cutoff: t, projection: projection),
            let p = f.landing, f.duration > f.age
          else {
            row.status = "no_landing"
            return row
          }
          row.status = "issued"
          row.contact = t + f.duration - f.age
          row.x = 1920 * p.x
          row.y = 1080 * p.y
          return row
        }
        let physical = Array(past.observed(since: max(start, t - 0.8), through: t))
        let sparse = past.rawForecastInput(at: t, sceneStart: scene, trackStart: start)
        let before = try issue(physical, sparse, req.court)
        var geometry = before
        var stable = before
        var cameraReady = false
        var historyReady = false
        if let current = await warp(t) {
          let corners = req.court.corners.compactMap { F.project(current, F.P($0.x, $0.y)) }
          let layout = CourtCorners(
            corners: corners.map { .init(x: $0.x, y: $0.y) }, serviceLines: req.court.serviceLines)
          if corners.count == 4, CourtProjection(layout, aspect: 16.0 / 9) != nil {
            cameraReady = true
            geometry = try issue(physical, sparse, layout)
            var mapped = [Double: BallObservation]()
            var complete = true
            if sparse.count >= 2 {
              for mark in physical + sparse where mapped[mark.time] == nil && mark.isVisible {
                guard let h = await warp(mark.time),
                  let xy = F.project(current * h.inverse, F.P(mark.x!, mark.y!)),
                  (0...1).contains(xy.x), (0...1).contains(xy.y)
                else {
                  complete = false
                  break
                }
                mapped[mark.time] = BallObservation(time: mark.time, x: xy.x, y: xy.y)
              }
              if complete {
                stable = try issue(
                  physical.map { mapped[$0.time] ?? $0 }, sparse.map { mapped[$0.time] ?? $0 },
                  layout)
                historyReady = true
              }
            }
          }
        }
        rows.append(
          Row(
            tick: tick, baseline: before, geometry: geometry, stabilized: stable,
            cameraReady: cameraReady, historyReady: historyReady))
      }
      results[url.deletingPathExtension().lastPathComponent] = rows
      try JSONEncoder().encode(results).write(to: URL(fileURLWithPath: args[3]), options: .atomic)
    }
  }
}

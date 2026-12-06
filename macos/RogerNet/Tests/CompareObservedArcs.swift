// Reconstruct a hidden instant from supplied past observations using the shipped and candidate history curves.
import Foundation

@main enum CompareObservedArcs {
  struct Example: Decodable {
    let id: String
    let time: Double
    let marks: [BallObservation]
  }
  struct Estimate: Encodable {
    let id: String
    let old, new: [Double]
  }
  static func at(_ t: Double, _ a: [RibbonKnot]) -> [Double]? {
    guard let i = a.firstIndex(where: { $0.time >= t }), i > 0 else { return nil }
    let p = a[i - 1]
    let q = a[i]
    let u = (t - p.time) / (q.time - p.time)
    return [p.point.x + (q.point.x - p.point.x) * u, p.point.y + (q.point.y - p.point.y) * u]
  }
  static func main() throws {
    let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
    let rows = try JSONDecoder().decode([Example].self, from: data)
    var results = [Estimate]()
    for r in rows {
      guard let last = r.marks.last?.time, last > r.time,
        !r.marks.contains(where: { $0.time == r.time })
      else { throw CocoaError(.fileReadCorruptFile) }
      let shipped = BallDisplayTrail(r.marks[...], through: last, source: .reviewed)
      guard let run = shipped.strokes.last, let first = run.first, let final = run.last,
        final.time == last, let new = at(r.time, run)
      else { continue }
      let knots = shipped.marks.filter { $0.time >= first.time && $0.time <= last }
      let candidate = ObservedArcInterpolation.samples(knots)
      for knot in knots {
        precondition(candidate.contains(where: { $0.time == knot.time && $0.point == knot.point }))
      }
      guard let a = at(r.time, ForecastRibbon.samples(knots, maxTimeStep: 1.0 / 120)),
        let b = at(r.time, candidate), b == new
      else { throw CocoaError(.fileReadCorruptFile) }
      results.append(.init(id: r.id, old: a, new: b))
    }
    try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(results))
  }
}

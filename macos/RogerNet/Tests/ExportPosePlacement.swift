// Export completed foot histories and the shipping placement baseline for the train/validation-only fit.
import Foundation

@main enum ExportPosePlacement {
    struct Recording: Decodable {
        let observations: [PlayerPair]
        let cuts: [Double]
    }
    struct Row: Encodable {
        let t, horizon: Double
        let near: Bool
        let features: [Double]
        let base: PlayerPoint
        let target: PlayerPoint
    }
    static func main() throws {
        let a = CommandLine.arguments
        guard a.count == 4 else { throw CocoaError(.fileReadInvalidFileName) }
        let folder = URL(fileURLWithPath: a[1])
        let list = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: a[2])))
        var result: [String:[Row]] = [:]
        for name in list {
            let record = try JSONDecoder().decode(Recording.self, from: Data(contentsOf: folder.appendingPathComponent(name + ".json")))
            let rows = record.observations
            var examples: [Row] = []
            for row in rows {
                let cut = record.cuts.last { $0 <= row.t } ?? 0
                let end = record.cuts.first { $0 > row.t } ?? .infinity
                let paths = PlayerMotion.forecast(at: row.t, observations: rows, sceneStart: cut)
                for near in [true, false] {
                    let points = near ? paths.near : paths.far
                    guard (near ? row.nearPose : row.farPose) != nil else { continue }
                    for p in points where PlayerPoseTransformer.horizons.contains(p.horizon) {
                        let t = row.t + p.horizon
                        let base = PlayerPoint(x: p.x, y: p.y)
                        guard t < end, let future = rows.min(by: { abs($0.t - t) < abs($1.t - t) }),
                              abs(future.t - t) <= 0.115, future.t < end,
                              (near ? future.nearPose : future.farPose) != nil,
                              let target = near ? future.near : future.far,
                              let x = PoseFootPlacement.features(at: row.t, rows: rows, since: cut, near: near, base: base) else { continue }
                        examples.append(Row(t: row.t, horizon: p.horizon, near: near, features: x, base: base, target: target))
                    }
                }
            }
            result[name] = examples
        }
        try JSONEncoder().encode(result).write(to: URL(fileURLWithPath: a[3]), options: .atomic)
    }
}

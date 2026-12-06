// Score actual native full-screen joint forecasts against future Vision measurements on reserved matches.
import Foundation

@main enum ScorePlayerPoses {
    struct Recording: Decodable {
        let width, height: Int
        let observations: [PlayerPair]
        let cuts: [Double]
    }

    struct Score: Codable {
        var eligible = 0, issued = 0, joints = 0
        var priorIssued = 0, priorJoints = 0, hits15 = 0, priorHits15 = 0
        var model = 0.0, frozen = 0.0, translated = 0.0, shape = 0.0, frozenShape = 0.0
        var previousScreen = 0.0, foot = 0.0, previousFoot = 0.0, heldFoot = 0.0
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard (5...6).contains(args.count) else { throw CocoaError(.fileReadInvalidFileName) }
        let model = try PlayerPoseTransformer(modelURL: URL(fileURLWithPath: args[1]))
        let reference = try args.count == 6 ? PlayerPoseTransformer(modelURL: URL(fileURLWithPath: args[5])) : nil
        let folder = URL(fileURLWithPath: args[2])
        let fileList = try Data(contentsOf: URL(fileURLWithPath: args[3]))
        let names = try JSONDecoder().decode([String:[String]].self, from: fileList)["test"]!
        var scores: [String: [String: Score]] = [:]
        for name in names {
            let raw = try JSONDecoder().decode(Recording.self, from: Data(contentsOf: folder.appendingPathComponent(name + ".json")))
            let rows = raw.observations
            for row in rows {
                let cut = raw.cuts.last { $0 <= row.t } ?? 0
                let nextCut = raw.cuts.first { $0 > row.t } ?? .infinity
                let poses = try model.forecast(at: row.t, observations: rows, sceneStart: cut)
                let prior = try reference?.forecast(at: row.t, observations: rows, sceneStart: cut) ?? poses
                let foot = PlayerMotion.forecast(at: row.t, observations: rows, sceneStart: cut)
                for near in [true, false] {
                    let side = near ? "near" : "far"
                    let current = near ? row.nearPose : row.farPose
                    let currentFoot = near ? row.near : row.far
                    let forecast = near ? poses.near : poses.far
                    let previous = near ? prior.near : prior.far
                    let paths = near ? foot.near : foot.far
                    for h in PlayerPoseTransformer.horizons {
                        let t = row.t + h
                        guard t < nextCut, let r = rows.min(by: { abs($0.t - t) < abs($1.t - t) }),
                              abs(r.t - t) <= 0.115, r.t < nextCut,
                              let actual = near ? r.nearPose : r.farPose,
                              let actualFoot = near ? r.near : r.far else { continue }
                        let key = String(h)
                        var score = scores[side]?[key] ?? Score()
                        score.eligible += 1
                        if let before = previous.first(where: { $0.horizon == h }), let current {
                            score.priorIssued += 1
                            score.priorJoints += actual.joints.keys.filter { before.pose.joints[$0] != nil && current.joints[$0] != nil }.count
                        }
                        if let future = forecast.first(where: { $0.horizon == h }),
                           let before = previous.first(where: { $0.horizon == h }),
                           let anchor = paths.first(where: { $0.horizon == h }), let current, let currentFoot {
                            score.issued += 1
                            func distance(_ dx: Double, _ dy: Double) -> Double {
                                hypot(dx * Double(raw.width), dy * Double(raw.height))
                            }
                            score.foot += distance(future.anchor.x - actualFoot.x, future.anchor.y - actualFoot.y)
                            score.previousFoot += distance(before.anchor.x - actualFoot.x, before.anchor.y - actualFoot.y)
                            score.heldFoot += distance(currentFoot.x - actualFoot.x, currentFoot.y - actualFoot.y)
                            for (joint, point) in actual.joints {
                                guard let predicted = future.pose.joints[joint], let last = current.joints[joint],
                                      let old = before.pose.joints[joint] else { continue }
                                let baselineMiss = distance(point.x - old.x, point.y - old.y)
                                let forecastMiss = distance(point.x - predicted.x, point.y - predicted.y)
                                score.previousScreen += baselineMiss
                                if baselineMiss <= 15 { score.priorHits15 += 1 }
                                if forecastMiss <= 15 { score.hits15 += 1 }
                                let predictedDx = predicted.x - future.anchor.x, predictedDy = predicted.y - future.anchor.y
                                let lastDx = last.x - currentFoot.x, lastDy = last.y - currentFoot.y
                                let actualDx = point.x - actualFoot.x, actualDy = point.y - actualFoot.y
                                score.model += forecastMiss
                                score.frozen += distance(point.x - last.x, point.y - last.y)
                                score.translated += distance(point.x - anchor.x - lastDx, point.y - anchor.y - lastDy)
                                score.shape += distance(actualDx - predictedDx, actualDy - predictedDy)
                                score.frozenShape += distance(actualDx - lastDx, actualDy - lastDy)
                                score.joints += 1
                            }
                        }
                        scores[side, default: [:]][key] = score
                    }
                }
                // Removing every later observation must preserve each emitted native pose exactly.
                if !poses.near.isEmpty || !poses.far.isEmpty {
                    let causal = try model.forecast(at: row.t, observations: rows.filter { $0.t <= row.t }, sceneStart: cut)
                    precondition(causal == poses, "Future observations changed a pose forecast.")
                }
            }
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(scores).write(to: URL(fileURLWithPath: args[4]), options: .atomic)
    }
}

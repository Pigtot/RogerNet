// Verify causal seeks and score three-second player forecasts against later video observations.
import Foundation

private struct ReviewedFeet: Decodable { let observations: [PlayerPair] }

private struct MovieMarks: Decodable {
    let width, height: Int
    let cuts: [Double]
    let observations: [BallObservation]
    let sourceURL: URL?
}

private struct Score: Encodable {
    var eligible = 0, scored = 0
    var motionSum = 0.0, holdSum = 0.0
    var meanMotionPx: Double? { scored > 0 ? motionSum / Double(scored) : nil }
    var meanHoldPx: Double? { scored > 0 ? holdSum / Double(scored) : nil }

    enum CodingKeys: String, CodingKey { case eligible, scored, meanMotionPx, meanHoldPx }
    func encode(to encoder: Encoder) throws {
        var box = encoder.container(keyedBy: CodingKeys.self)
        try box.encode(eligible, forKey: .eligible)
        try box.encode(scored, forKey: .scored)
        try box.encodeIfPresent(meanMotionPx, forKey: .meanMotionPx)
        try box.encodeIfPresent(meanHoldPx, forKey: .meanHoldPx)
    }
}

@main
enum CheckMotion {
    static func main() throws {
        let ball = (0..<50).map { i in BallObservation(time: Double(i) * 0.2, x: 0.1 + Double(i % 5) * 0.13, y: 0.6) }
        let players = ball.map { PlayerPair(t: $0.time, near: .init(x: $0.x!, y: 0.8), far: nil) }
        let time = 6.1
        let past = BallHistory.forecast(at: time, observations: ball.filter { $0.time <= time }, sceneStart: 0)
        precondition(past.count == 7 && past == BallHistory.forecast(at: time, observations: ball, sceneStart: 0))
        let warmup = BallHistory.forecast(at: 1.2, observations: ball, sceneStart: 0)
        let latest = ball.last { $0.time <= 1.2 }!
        precondition(warmup.last?.x == latest.x && warmup.last?.y == latest.y)
        precondition(BallHistory.forecast(at: time, observations: ball, sceneStart: 5.8).isEmpty)
        let trail = PlayerMotion.forecast(at: time, observations: players, sceneStart: 0)
        precondition(trail.near.last?.horizon == 3 && trail.far.isEmpty)
        precondition(trail == PlayerMotion.forecast(at: time, observations: players.filter { $0.t <= time }, sceneStart: 0))
        precondition(PlayerMotion.forecast(at: time, observations: players, sceneStart: time).near.isEmpty)
        // Seeking into the next camera shot must forget the learned recovery location too.
        let alteredBeforeCut = players.map { row in
            row.t < 2 ? PlayerPair(t: row.t, near: .init(x: 0.99, y: 0.99), far: nil) : row
        }
        precondition(PlayerMotion.forecast(at: time, observations: players, sceneStart: 2) ==
                     PlayerMotion.forecast(at: time, observations: alteredBeforeCut, sceneStart: 2))
        guard let path = CommandLine.arguments.dropFirst().first else { return }
        let folder = URL(fileURLWithPath: path)
        let anchorFolder = CommandLine.arguments.dropFirst(2).first.map { URL(fileURLWithPath: $0) }
        let split = CommandLine.arguments.dropFirst(3).first ?? "all"
        let metricLead = CommandLine.arguments.dropFirst(7).first.flatMap(Double.init) ?? 3
        precondition(PlayerMotion.horizons.contains(metricLead))
        let development = ["FZVowjaH2Aw", "vqEQEFixXog"]
        let settings: PlayerMotion.Settings?
        if CommandLine.arguments.count >= 6, let recovery = Double(CommandLine.arguments[4]),
           let speed = Double(CommandLine.arguments[5]), recovery > 0, speed >= 0 {
            precondition(split == "development", "Only compare candidate settings on the two development clips.")
            let memory = CommandLine.arguments.dropFirst(6).first.flatMap(Double.init) ?? 30
            settings = .init(recoverySeconds: recovery, initialSpeedWeight: speed, historySeconds: memory)
        } else { settings = nil }
        let clips = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasSuffix(".players.json") }.sorted { $0.path < $1.path }
        precondition(!clips.isEmpty, "Pass a match library containing .players.json and .roger.json files")
        var scores: [String: Score] = [:]
        for clip in clips {
            let name = clip.deletingPathExtension().deletingPathExtension().lastPathComponent
            if split == "development" && !development.contains(name) { continue }
            if split == "new-clips" && development.contains(name) { continue }
            let track = try JSONDecoder().decode(PlayerTrack.self, from: Data(contentsOf: clip))
            let reviewed = try anchorFolder.map {
                try JSONDecoder().decode(ReviewedFeet.self, from: Data(contentsOf:
                    $0.appendingPathComponent(name + ".player-anchors.json"))).observations
            }
            let movie = try JSONDecoder().decode(MovieMarks.self, from: Data(contentsOf: folder.appendingPathComponent(name + ".roger.json")))
            let upload = movie.sourceURL.flatMap { url in
                URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?
                    .first { $0.name == "v" }?.value ?? url.lastPathComponent
            } ?? name
            let cuts = (track.cuts + movie.cuts).sorted()
            // Score the real-mark fallback on the same visible cutoffs as a hold-position rule.
            // Here only scoring looks forward; the native predictor saw solely the completed prefix.
            for mark in movie.observations where mark.isVisible {
                let scene = movie.cuts.last { $0 <= mark.time } ?? 0
                let end = movie.cuts.first { $0 > mark.time } ?? (movie.observations.last?.time ?? 0).nextUp
                let issued = BallHistory.forecast(at: mark.time, observations: movie.observations, sceneStart: scene)
                for p in issued where p.horizon >= 3 && mark.time + p.horizon < end {
                    let key = "ball_history_\(Int(p.horizon))s"
                    scores[key, default: Score()].eligible += 1
                    let goal = mark.time + p.horizon
                    let available = movie.observations.filter { $0.isVisible && $0.time > mark.time && $0.time < end && abs($0.time - goal) <= 0.06 }
                    guard let target = available.min(by: { abs($0.time - goal) < abs($1.time - goal) }),
                          let tx = target.x, let ty = target.y, let x = mark.x, let y = mark.y else { continue }
                    scores[key, default: Score()].scored += 1
                    scores[key, default: Score()].motionSum += hypot((p.x - tx) * Double(movie.width), (p.y - ty) * Double(movie.height))
                    scores[key, default: Score()].holdSum += hypot((x - tx) * Double(movie.width), (y - ty) * Double(movie.height))
                }
            }
            for row in (reviewed ?? track.observations) {
                let first = cuts.last { $0 <= row.t } ?? 0
                let end = cuts.first { $0 > row.t } ?? max(track.observations.last?.t ?? 0, reviewed?.last?.t ?? 0).nextUp
                guard row.t + 3 < end else { continue }
                let prefix = track.observations.filter { $0.t >= max(first, row.t - 0.4) && $0.t <= row.t }
                let forecast = PlayerMotion.forecast(at: row.t, observations: track.observations,
                                                    sceneStart: first, settings: settings)
                let tolerance = reviewed == nil ? 0.11 : 0.03
                let future = (reviewed ?? track.observations).filter {
                    $0.t > row.t && $0.t < end && abs($0.t - row.t - metricLead) <= tolerance
                }
                for (name, predicted, key) in [
                    ("near", forecast.near.first { $0.horizon == metricLead }, \PlayerPair.near),
                    ("far", forecast.far.first { $0.horizon == metricLead }, \PlayerPair.far)
                ] {
                    guard let point = prefix.compactMap({ $0[keyPath: key] }).last else { continue }
                    let scoreKeys = [name, "source/\(upload)/\(name)"]
                    for k in scoreKeys { scores[k, default: Score()].eligible += 1 }
                    let marked = future.filter { $0[keyPath: key] != nil }
                        .min { abs($0.t - row.t - metricLead) < abs($1.t - row.t - metricLead) }
                    guard let target = marked?[keyPath: key], let predicted else { continue }
                    func error(_ x: Double, _ y: Double) -> Double {
                        hypot(Double(movie.width) * (x - target.x), Double(movie.height) * (y - target.y))
                    }
                    for k in scoreKeys {
                        scores[k, default: Score()].scored += 1
                        scores[k, default: Score()].motionSum += error(predicted.x, predicted.y)
                        scores[k, default: Score()].holdSum += error(point.x, point.y)
                    }
                }
            }
        }
        let json = JSONEncoder()
        json.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try json.encode(scores), as: UTF8.self))
    }
}

// Score real moving-image proposals using trees learned from labeled RacketVision training matches.
import Foundation
import simd

struct BallAppearanceRanker: Sendable, Decodable {
    private struct Node: Decodable, Sendable {
        let feature: Int
        let threshold: Float
        let left, right: Int
        let value: Float
        let leaf: Bool

        init(from decoder: Decoder) throws {
            var data = try decoder.unkeyedContainer()
            feature = try data.decode(Int.self)
            threshold = try data.decode(Float.self)
            left = try data.decode(Int.self)
            right = try data.decode(Int.self)
            value = try data.decode(Float.self)
            leaf = try data.decode(Bool.self)
        }
    }

    private struct Ensemble: Sendable, Decodable {
        let features: Int
        let initial: Float
        let trees: [[Node]]

        func valid(for count: Int) -> Bool {
            guard features == count, initial.isFinite, !trees.isEmpty else { return false }
            return trees.allSatisfy { tree in
                !tree.isEmpty && tree.enumerated().allSatisfy { index, node in
                    if node.leaf { return node.value.isFinite }
                    return node.feature >= 0 && node.feature < features && node.threshold.isFinite &&
                        node.left > index && node.left < tree.count && node.right > index && node.right < tree.count
                }
            }
        }

        func score(_ values: [Float]) -> Float {
            guard values.count == features else { return -.infinity }
            var result = initial
            for tree in trees {
                var index = 0
                while !tree[index].leaf {
                    let node = tree[index]
                    index = values[node.feature] <= node.threshold ? node.left : node.right
                }
                result += tree[index].value
            }
            return result
        }
    }

    private enum Keys: String, CodingKey { case compact }
    private let full: Ensemble
    private let compact: Ensemble?

    init(from decoder: Decoder) throws {
        full = try Ensemble(from: decoder)
        let container = try decoder.container(keyedBy: Keys.self)
        compact = try container.decodeIfPresent(Ensemble.self, forKey: .compact)
        guard full.valid(for: 165), compact?.valid(for: 41) != false else { throw ModelError.invalid }
    }

    static func load(_ url: URL) throws -> Self {
        try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    // The texture rings were learned on full-HD broadcasts. On a 240-line source
    // the sampling grid cannot resolve that shape and may follow the previous image.
    static func supports(width: Double, height: Double) -> Bool { min(width, height) >= 480 }

    var hasCompactRanker: Bool { compact != nil }
    func compactScore(_ values: [Float]) -> Float { compact?.score(values) ?? -.infinity }

    static let bundled: Self? = {
        guard let url = Bundle.main.url(forResource: "BallRanker", withExtension: "json") else { return nil }
        return try? load(url)
    }()

    func score(_ values: [Float]) -> Float { full.score(values) }

    private enum ModelError: Error { case invalid }
}

struct RankedBallTracks {
    private struct Track {
        let id, count: Int
        let x, v: SIMD2<Double>
        let time, evidence, logit: Double
    }
    private var history: [Track] = []
    private var lastID: Int?
    private var lastTime = -Double.infinity
    private var nextID = 0

    mutating func observe(_ proposals: [BallProposal], model: BallAppearanceRanker, at t: Double,
                          width: Int, height: Int) -> (xy: SIMD2<Double>, starts: Bool)? {
        let scores = proposals.map { (SIMD2(Double($0.x), Double($0.y)), Double(model.score($0.features))) }
        return observe(scores, at: t, width: width, height: height)
    }

    mutating func observe(_ scores: [(point: SIMD2<Double>, logit: Double)], at t: Double,
                          width: Int, height: Int) -> (xy: SIMD2<Double>, starts: Bool)? {
        let scored = scores.filter { $0.logit >= -5.5 }.sorted { $0.logit > $1.logit }.prefix(22)
        let image = SIMD2(Double(width)*1080/Double(height), 1080)
        var now: [Track] = []
        for (point, logit) in scored {
            let x = point * image
            nextID += 1
            var best = Track(id: nextID, count: 1, x: x, v: .zero, time: t, evidence: logit, logit: logit)
            for old in history {
                let dt = t - old.time
                guard dt > 0 && dt <= 0.12 else { continue }
                let shift = x - old.x
                let dist = simd_length(shift)
                guard dist < 3400*dt+5 else { continue }
                let error = simd_length(shift-old.v*dt)
                let radius = 5.5 + 0.22*dist + dt*dt*2400
                let cost = old.count == 1 ? min(2.2, dist/40) : error/radius
                if old.count > 1 && cost > 4 { continue }
                let persistence = min(5.0, max(-1,old.evidence)*0.68) + 1.8 - cost - max(0,dt - 0.035)*14
                let candidate = logit + persistence
                guard candidate > best.evidence else { continue }
                best = Track(id: old.id, count: old.count+1, x: x, v: shift/dt, time: t,
                             evidence: candidate, logit: logit)
            }
            now.append(best)
        }
        now.sort { $0.evidence > $1.evidence }
        history = Array(now.prefix(18)) + Array(history.filter { t-$0.time <= 0.08 }.prefix(30))
        guard let best = now.first, best.evidence >= 0.6, best.logit >= -3.8 else { return nil }
        let starts = lastID != best.id || t-lastTime > 0.12
        lastID = best.id
        lastTime = t
        return (best.x / image, starts)
    }
}

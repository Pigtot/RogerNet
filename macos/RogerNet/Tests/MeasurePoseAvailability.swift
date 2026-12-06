// Count supported three-second figures at decoded source timestamps without opening a window.
import CryptoKit
import Foundation

@main enum MeasurePoseAvailability {
    struct Recording: Decodable {
        let movie, sha256: String
        let observations: [PlayerPair]
        let cuts: [Double]
    }
    struct Counts: Codable {
        var frames = 0, near = 0, far = 0, pair = 0, noRecentRow = 0
        var missingNearOnly = 0, missingFarOnly = 0, missingBoth = 0, bothObservedModelWithheld = 0
    }
    struct Comparison: Codable {
        let before, after: Counts
        let pairedGains, pairedLosses: Int
    }
    struct Evidence {
        let t: Double
        let observedNear, observedFar, forecastNear, forecastFar: Bool
    }

    static func evidence(_ r: Recording, model: PlayerPoseTransformer) throws -> [Evidence] {
        var prefix: [PlayerPair] = []
        return try r.observations.map { row in
            prefix.append(row)
            let p = try model.forecast(at: row.t, observations: prefix, sceneStart: r.cuts.last { $0 <= row.t } ?? 0)
            func hasLimb(_ projections: [PlayerPoseProjection]) -> Bool {
                guard let pose = projections.first(where: { $0.horizon == 3 })?.pose else { return false }
                return PlayerPose.limbs.contains { pose.joints[$0.0] != nil && pose.joints[$0.1] != nil }
            }
            return Evidence(t:row.t, observedNear:row.nearPose != nil, observedFar:row.farPose != nil,
                            forecastNear:hasLimb(p.near), forecastFar:hasLimb(p.far))
        }
    }

    static func observe(_ e: Evidence?, at t: Double, since cut: Double, counts: inout Counts) -> Bool {
        counts.frames += 1
        guard let e, e.t >= cut, e.t <= t + 1e-7, t-e.t <= 0.22 else {
            counts.noRecentRow += 1
            return false
        }
        counts.near += e.forecastNear ? 1 : 0
        counts.far += e.forecastFar ? 1 : 0
        let pair = e.forecastNear && e.forecastFar
        counts.pair += pair ? 1 : 0
        if !e.observedNear && !e.observedFar { counts.missingBoth += 1 }
        else if !e.observedNear { counts.missingNearOnly += 1 }
        else if !e.observedFar { counts.missingFarOnly += 1 }
        else if !pair { counts.bothObservedModelWithheld += 1 }
        return pair
    }

    static func main() async throws {
        let a = CommandLine.arguments
        guard a.count == 7 else { throw CocoaError(.fileReadInvalidFileName) }
        let folders = a.dropFirst().map { URL(fileURLWithPath:$0) }
        let model = try PlayerPoseTransformer(modelURL:folders[3])
        var result: [String:Comparison] = [:]
        for file in try FileManager.default.contentsOfDirectory(at: folders[0], includingPropertiesForKeys:nil) where file.pathExtension == "json" {
            let before = try JSONDecoder().decode(Recording.self, from: Data(contentsOf:file))
            let after = try JSONDecoder().decode(Recording.self, from: Data(contentsOf:folders[1].appendingPathComponent(file.lastPathComponent)))
            let movie = folders[2].appendingPathComponent(before.movie+".mp4")
            let sha = SHA256.hash(data: try Data(contentsOf:movie,options:.mappedIfSafe)).map { String(format:"%02x",$0) }.joined()
            guard sha == before.sha256, sha == after.sha256, before.cuts == after.cuts,
                  before.observations.map(\.t) == after.observations.map(\.t) else { throw CocoaError(.fileReadCorruptFile) }
            let base = try evidence(before,model:model), selected = try evidence(after,model:model)
            // ffprobe's show_frames decodes every frame with a software decoder, even in a headless sandbox.
            struct Probe: Decodable {
                struct Frame: Decodable { let best_effort_timestamp_time: String }
                let frames: [Frame]
            }
            let pts = try JSONDecoder().decode(Probe.self, from: Data(contentsOf: folders[4].appendingPathComponent(file.lastPathComponent)))
            var old = Counts(), new = Counts(), gained = 0, lost = 0, row = -1, previous = -Double.infinity
            guard !pts.frames.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
            for frame in pts.frames {
                guard let t = Double(frame.best_effort_timestamp_time), t.isFinite, t > previous else { throw CocoaError(.fileReadCorruptFile) }
                while row+1 < base.count && base[row+1].t <= t+1e-7 { row += 1 }
                let cut = before.cuts.last { $0 <= t+1e-7 } ?? 0
                let b = observe(row >= 0 ? base[row] : nil, at:t,since:cut,counts:&old)
                let c = observe(row >= 0 ? selected[row] : nil, at:t,since:cut,counts:&new)
                gained += c && !b ? 1 : 0
                lost += b && !c ? 1 : 0
                previous = t
            }
            result[before.movie] = Comparison(before:old,after:new,pairedGains:gained,pairedLosses:lost)
        }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted,.sortedKeys]
        try enc.encode(result).write(to:folders[5],options:.atomic)
    }
}

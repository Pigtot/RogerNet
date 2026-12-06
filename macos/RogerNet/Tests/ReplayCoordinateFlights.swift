// Issue native forecasts from published, timed coordinates. This executable never receives contact labels.
import Foundation

@main enum ReplayCoordinateFlights {
    struct Shot: Decodable {
        let name: String
        let court: CourtCorners
        let width, height: Double
        let marks: [BallObservation]
    }
    struct Issue: Encodable {
        let time: Double
        var status = "insufficient_history"
        var contactTime: Double?
        var impactCenter, rebound100ms: [Double]?
    }
    struct Reconstruction: Encodable {
        let index: Int
        let curve, line: [Double]
    }
    struct Result: Encodable {
        let name: String
        let issues: [Issue]
        let reconstructed: [Reconstruction]
    }
    struct Failure: LocalizedError {
        let reason: String
        var errorDescription: String? { reason }
    }

    static func location(_ path: [RibbonKnot], at time: Double) -> CGPoint? {
        if let exact = path.first(where: { abs($0.time-time) < 1e-10 }) { return exact.point }
        guard let i = path.firstIndex(where: { $0.time > time }), i > 0 else { return nil }
        let a = path[i-1], b = path[i], f = (time-a.time)/(b.time-a.time)
        return CGPoint(x:a.point.x + f*(b.point.x-a.point.x), y:a.point.y + f*(b.point.y-a.point.y))
    }

    static func replay(_ shot: Shot, model: BallForecaster, half: HalfSecondForecaster, early: Bool) throws -> Result {
        guard let camera = CourtProjection(shot.court, aspect: shot.width/shot.height), shot.marks.count >= 3,
              zip(shot.marks, shot.marks.dropFirst()).allSatisfy({ $0.time < $1.time }) else {
            throw Failure(reason: "Invalid camera or time series for " + shot.name)
        }
        func pixels(_ p: CGPoint) -> [Double] { [p.x*shot.width, p.y*shot.height] }
        var issues = [Issue](), reconstructed = [Reconstruction]()
        for i in shot.marks.indices {
            let t = shot.marks[i].time
            var issue = Issue(time:t)
            defer { issues.append(issue) }
            let past = Array(shot.marks[...i])
            let input = past.rawForecastInput(at:t, sceneStart:0, trackStart:0)
            var points = [ForecastPoint]()
            if input.count >= 3 {
                issue.status = "no_ball_forecast"
                points = try model.predict(at:t, observations:input, sceneStart:0)
                if let j = points.firstIndex(where: { $0.horizon == 0.5 }),
                   let replacement = try half.predict(at:t, observations:input, sceneStart:0) { points[j] = replacement }
            }
            let marks = Array(past.observed(since:max(0,t-0.8), through:t))
            if points.isEmpty {
                // Research-only cold start. Six actual positions spanning 0.15 s, without
                // a missing sample, allow a court physics fit with no learned target.
                guard early, marks.count >= 6 else { continue }
                let last = Array(marks.suffix(6))
                guard last.allSatisfy(\.isVisible), t - last[0].time >= 0.15,
                      t - last[5].time < 1e-8,
                      zip(last, last.dropFirst()).allSatisfy({ $1.time - $0.time <= 0.05 }) else { continue }
            }
            issue.status = "no_landing"
            guard let f = CourtFlight.fit(observations:marks, issued:points, cutoff:t, projection:camera), f.landing != nil,
                  let center = f.location(at:f.remaining) else { continue }
            issue.status = "issued"
            issue.contactTime = t+f.remaining
            issue.impactCenter = pixels(center)
            if let continuation = f.reboundSamples.first(where: { abs($0.lead-f.remaining-0.1) < 1e-9 }) {
                issue.rebound100ms = pixels(continuation.point)
            }
        }
        // Hide each interior mark. Both curves receive only the prefix through its right neighbour.
        for i in 1..<(shot.marks.count-1) {
            let a = shot.marks[i-1], b = shot.marks[i+1]
            guard a.isVisible, b.isVisible, shot.marks[i].isVisible else { continue }
            let prefix = Array(shot.marks[..<i]) + [b]
            let trail = BallDisplayTrail(prefix[...], through:b.time, source:.reviewed)
            let t = shot.marks[i].time
            guard let path = trail.strokes.last, let p = location(path, at:t) else { continue }
            let f = (t-a.time)/(b.time-a.time)
            let linear = CGPoint(x:a.x! + (b.x!-a.x!)*f, y:a.y! + (b.y!-a.y!)*f)
            reconstructed.append(Reconstruction(index:i, curve:pixels(p), line:pixels(linear)))
        }
        return Result(name:shot.name, issues:issues, reconstructed:reconstructed)
    }

    static func main() throws {
        let a = CommandLine.arguments.map { URL(fileURLWithPath:$0) }
        let early = CommandLine.arguments.last == "--short-prefix"
        guard a.count == (early ? 4 : 3) else { throw Failure(reason:"Pass app Resources, the label-free coordinate file and optionally --short-prefix.") }
        let model = try BallForecaster(modelURL:a[1].appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL:a[1].appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let shots = try JSONDecoder().decode([Shot].self, from:Data(contentsOf:a[2]))
        let result = try shots.map { try replay($0, model:model, half:half, early:early) }
        try FileHandle.standardOutput.write(contentsOf:JSONEncoder().encode(result))
    }
}

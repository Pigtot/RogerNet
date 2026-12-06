// Replay continuous, label-free coordinates using the installed single-Transformer flight pipeline.
import Foundation

@main enum ReplayFirstContact {
    struct Run: Decodable {
        let key: String
        let court: CourtCorners?
        let marks: [BallObservation]
        let ticks: [Int]
    }
    struct Estimate: Encodable {
        let key: String
        let tick: Int
        let x, y, lead: Double
    }
    static func main() async throws {
        let a = CommandLine.arguments
        guard a.count == 4 else { throw CocoaError(.fileReadInvalidFileName) }
        let resources = URL(fileURLWithPath: a[1])
        let model = try BallForecaster(modelURL: resources.appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL: resources.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let engine = ModelComparisonEngine(models: [.transformer: model], specialist: half)
        let runs = try JSONDecoder().decode([Run].self, from: Data(contentsOf: URL(fileURLWithPath: a[2])))
        var result = [Estimate]()
        for run in runs {
            guard let corners = run.court, let camera = CourtProjection(corners, aspect: 1280.0/720) else { continue }
            for i in run.ticks {
                let t = run.marks[i].time
                let input = run.marks.rawForecastInput(at: t, sceneStart: 0, trackStart: 0)
                guard input.filter(\.isVisible).count >= 2 else { continue }
                let points = try await engine.compare(at: t, observations: input, sceneStart: 0,
                                                      methods: [.transformer], allowEarlyHalf: true)[.transformer] ?? []
                guard !points.isEmpty else { continue }
                let observations = Array(run.marks.observed(since: max(0, t - 0.8), through: t))
                guard let flight = CourtFlight.fit(observations: observations, issued: points, cutoff: t, projection: camera),
                      flight.landing != nil, let center = flight.location(at: flight.remaining) else { continue }
                result.append(.init(key: run.key, tick: i, x: center.x * 1280, y: center.y * 720, lead: flight.remaining))
            }
        }
        try JSONEncoder().encode(result).write(to: URL(fileURLWithPath: a[3]), options: .atomic)
    }
}

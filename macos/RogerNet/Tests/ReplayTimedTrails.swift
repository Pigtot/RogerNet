// Issue three-second Studio trails using frozen movie detections. This replay never reads reference marks.
import CryptoKit
import Foundation

@main enum ReplayTimedTrails {
    struct Raw: Decodable {
        let observations: [BallObservation]
        let trackStarts, cuts: [Double]
        let width, height: Int
        let duration: Double
        let movieFile, movieSHA256: String
        let chunkSeconds: Double
    }
    struct Trace: Encodable {
        let tick: Int
        let historyStart: Double
        let anchor: [Double]
        let paths: [String: [[Double]]]
    }
    struct Output: Encodable {
        let movieFile, movieSHA256, rawSHA256: String
        let duration: Double
        let issued: [Trace]
    }
    static func main() async throws {
        let args = CommandLine.arguments.dropFirst().map { URL(fileURLWithPath: $0) }
        guard args.count >= 3 else { throw CocoaError(.fileReadInvalidFileName) }
        let resources = args[0], destination = args[1]
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        func package(_ name: String) -> URL {
            resources.appendingPathComponent(name + ".mlmodelc")
        }
        let methods: [BallMethod] = [.transformer, .gru, .pinn]
        var models: [BallMethod: BallForecaster] = [:]
        for method in methods { models[method] = try BallForecaster(modelURL: package(method.resource!)) }
        let specialist = try HalfSecondForecaster(modelURL: package("HalfSecondForecast"))
        let engine = ModelComparisonEngine(models: models, specialist: specialist)
        for file in args.dropFirst(2) {
            let bytes = try Data(contentsOf: file), raw = try JSONDecoder().decode(Raw.self, from: bytes)
            guard raw.width == 1920 && raw.height == 1080 && raw.chunkSeconds == 5 else {
                throw CocoaError(.fileReadCorruptFile)
            }
            var starts = Set(raw.trackStarts)
            var chunk = -1
            for row in raw.observations where Int(row.time / 5) != chunk {
                starts.insert(row.time)
                chunk = Int(row.time / 5)
            }
            let boundaries = starts.sorted()
            var traces: [Trace] = []
            // Studio's media observer runs at 12 Hz. Every 36th issued tick belongs to
            // the primary nonoverlapping grid, independent of review density or visibility.
            for tick in 0...Int(floor((raw.duration - 3) * 12)) {
                let cutoff = Double(tick)/12
                let scene = raw.cuts.last(where: { $0 <= cutoff }) ?? 0
                let start = boundaries.last(where: { $0 <= cutoff }) ?? scene
                let input = raw.observations.rawForecastInput(at: cutoff, sceneStart: scene, trackStart: start)
                guard let anchor = input.last, anchor.isVisible, cutoff - anchor.time <= 0.4,
                      let x = anchor.x, let y = anchor.y else { continue }
                let answers = try await engine.compare(at: cutoff, observations: input, sceneStart: scene)
                let origin = RibbonKnot(time: 0, point: .init(x: x*1920, y: y*1080))
                var paths: [String: [[Double]]] = [:]
                for method in methods {
                    let endpoints = (answers[method] ?? []).filter { $0.horizon <= 3 }
                    let knots = [origin] + endpoints.map {
                        RibbonKnot(time: $0.horizon, point: .init(x: $0.x*1920, y: $0.y*1080))
                    }
                    let runs = ForecastRibbon.runs(knots, schedule: [0]+BallForecaster.forecastHorizons)
                    guard runs.count == 1, let run = runs.first, run.last?.time == 3 else { continue }
                    paths[method.rawValue] = ForecastRibbon.samples(run).map { [$0.time, $0.point.x, $0.point.y] }
                }
                guard paths.count == methods.count else { continue }
                traces.append(.init(tick: tick, historyStart: input[0].time,
                                    anchor: [origin.point.x, origin.point.y], paths: paths))
            }
            let hash = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            let output = Output(movieFile: raw.movieFile, movieSHA256: raw.movieSHA256, rawSHA256: hash,
                                duration: raw.duration, issued: traces)
            let stem = URL(fileURLWithPath: raw.movieFile).deletingPathExtension().lastPathComponent
            try JSONEncoder().encode(output).write(to: destination.appendingPathComponent(stem + ".json"), options: .atomic)
            print(stem, traces.count, "complete issued three-second trails")
        }
    }
}

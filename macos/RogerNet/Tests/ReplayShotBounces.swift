// Replay the private app's first-bounce estimate at fixed times without reading contact labels.
import CryptoKit
import Foundation

@main enum ReplayShotBounces {
    struct Raw: Decodable {
        let observations: [BallObservation]
        let trackStarts, cuts: [Double]
        let width, height: Int
        let duration, chunkSeconds: Double
        let movieFile, movieSHA256: String
    }
    struct Catalog: Decodable {
        let movies: [String: CourtCorners]
        let calibrationSeconds: [String: Double]?
    }
    struct Issue: Encodable {
        let tick: Int
        var status: String
        var lastDetection, contact, x, y: Double?
    }
    struct Replay: Encodable {
        let movieSHA256, rawSHA256, courtSHA256, executableSHA256: String
        let issues: [Issue]
    }
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
        init(_ message: String) { self.message = message }
    }
    static func digest(_ bytes: Data) -> String {
        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }
    static func main() {
        do { try run() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }
    static func run() throws {
        let flag = "--metric-height"
        let estimate: CourtProjection.HeightEstimate = CommandLine.arguments.contains(flag) ? .courtGuide : .flightFit
        let args = CommandLine.arguments.filter { $0 != flag }.map { URL(fileURLWithPath: $0) }
        guard args.count >= 5 else { throw Failure("Pass app resources, court_frames.json, output folder and frozen detection files.") }
        let exe = digest(try Data(contentsOf: args[0]))
        let catalog = try Data(contentsOf: args[2])
        let layouts = try JSONDecoder().decode(Catalog.self, from: catalog)
        let courts = layouts.movies, calibrationTimes = layouts.calibrationSeconds ?? [:]
        let model = try BallForecaster(modelURL: args[1].appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL: args[1].appendingPathComponent("HalfSecondForecast.mlmodelc"))
        try FileManager.default.createDirectory(at: args[3], withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for file in args.dropFirst(4) {
            let bytes = try Data(contentsOf: file)
            let raw = try JSONDecoder().decode(Raw.self, from: bytes)
            let id = (raw.movieFile as NSString).deletingPathExtension
            guard raw.width == 1920, raw.height == 1080, raw.chunkSeconds == 5,
                  let layout = courts[id], let projection = CourtProjection(layout, aspect: 1920.0 / 1080, heightEstimate: estimate),
                  zip(raw.observations, raw.observations.dropFirst()).allSatisfy({ $0.time < $1.time })
            else { throw Failure("Missing calibration or invalid raw stream for " + id) }
            var starts = Set(raw.trackStarts)
            var chunk = -1
            for mark in raw.observations where Int(mark.time / 5) != chunk {
                chunk = Int(mark.time / 5)
                starts.insert(mark.time)
            }
            let boundaries = starts.sorted()
            var issues = [Issue]()
            // The original library was traced at 7 s. A new recording may have a
            // separately dated alignment. Never use it before its reference frame.
            let calibration = calibrationTimes[id] ?? 7
            guard calibration.isFinite, calibration >= 0, calibration < raw.duration
            else { throw Failure("Invalid alignment time for " + id) }
            for tick in Int(ceil(calibration * 12))..<Int(ceil(raw.duration * 12)) {
                let t = Double(tick) / 12
                var row = Issue(tick: tick, status: "no_history")
                defer { issues.append(row) }
                let scene = raw.cuts.last { $0 <= t } ?? 0
                guard scene <= calibration, t >= (layout.start ?? 0), t < (layout.end ?? raw.duration) else {
                    row.status = "no_calibration"
                    continue
                }
                let start = max(scene, boundaries.last { $0 <= t } ?? scene)
                // Truncate before either the sparse model history or dense flight fit sees any rows.
                let past = Array(raw.observations.observed(since: start, through: t))
                let input = past.rawForecastInput(at: t, sceneStart: scene, trackStart: start)
                guard input.count >= 2 else { continue }
                var points = try model.predict(at: t, observations: input, sceneStart: scene)
                if let i = points.firstIndex(where: { $0.horizon == 0.5 }),
                   let prediction = try half.predict(at: t, observations: input, sceneStart: scene) {
                    points[i] = prediction
                }
                let marks = Array(past.observed(since: max(start, t - 0.8), through: t))
                row.lastDetection = marks.last?.time
                guard !points.isEmpty, let f = CourtFlight.fit(observations: marks, issued: points, cutoff: t,
                                                             projection: projection),
                      let p = f.landing, f.duration > f.age else {
                    row.status = "no_landing"
                    continue
                }
                row.status = "issued"
                row.contact = t + f.duration - f.age
                row.x = p.x * 1920
                row.y = p.y * 1080
            }
            let result = Replay(movieSHA256: raw.movieSHA256, rawSHA256: digest(bytes),
                                courtSHA256: digest(catalog), executableSHA256: exe, issues: issues)
            try encoder.encode(result).write(to: args[3].appendingPathComponent(id + ".json"), options: .atomic)
        }
    }
}

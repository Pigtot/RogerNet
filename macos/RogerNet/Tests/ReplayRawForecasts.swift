// Replay the shipped forecast models from raw movie detections without opening any reviewed labels.
import AVFoundation
import CryptoKit
import Foundation

@main enum ReplayRawForecasts {
    struct Input: Decodable {
        let movieFile: String
        let movieSHA256: String
        let executableSHA256: String
        let chunkSeconds: Double
        let width, height: Int
        let observations: [BallObservation]
        let cuts: [Double]
        let trackStarts: [Double]?
    }
    struct Target: Encodable {
        let cutoff: Double
        let target: Double
        let horizon: Double
        let anchorTime: Double
        let historyStart: Double
        let historyCount: Int
        let xy: [String: [Double]]
    }
    struct Report: Encodable {
        let movieFile: String
        let movieSHA256: String
        let rawSHA256: String
        let detectorSHA256: String
        let executableSHA256: String
        let modelFilesSHA256: [String: String]
        let frameCount: Int
        let attempted: [String: Int]
        let forecasts: [Target]
    }
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static func hash(_ url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var digest = SHA256()
        while let data = try file.read(upToCount: 1 << 20), !data.isEmpty { digest.update(data: data) }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func assetTimes(_ movie: URL) async throws -> [CMTime] {
        let asset = AVURLAsset(url: movie, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Failure(message: "No video track.") }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        reader.add(output)
        guard reader.startReading() else { throw Failure(message: "Could not read compressed video.") }
        var frames = [CMTime]()
        while let sample = output.copyNextSampleBuffer() {
            guard sample.numSamples > 0 else { continue }
            frames += try sample.sampleTimingInfos().map(\.presentationTimeStamp).filter(\.isNumeric)
        }
        guard reader.status == .completed else { throw Failure(message: "Incomplete movie timestamp read.") }
        frames.sort { $0 < $1 }
        return frames.enumerated().compactMap { i, t in i == 0 || t != frames[i-1] ? t : nil }
    }

    static func main() async throws {
        var args = CommandLine.arguments
        struct CourtCatalog: Decodable { let movies: [String: CourtCorners] }
        var courts: [String: CourtCorners] = [:]
        if let option = args.firstIndex(of: "--court") {
            guard option + 1 < args.count else { throw Failure(message: "Pass a court catalog after --court.") }
            let file = URL(fileURLWithPath: args[option + 1])
            courts = try JSONDecoder().decode(CourtCatalog.self, from: Data(contentsOf: file)).movies
            args.removeSubrange(option...option + 1)
        }
        guard args.count >= 5 else { throw Failure(message: "Usage: replay MODEL_RESOURCE_FOLDER MOVIE_FOLDER OUTPUT_FOLDER RAW_DETECTIONS_JSON [...] [--court CATALOG]") }
        let files = FileManager.default
        let resources = URL(fileURLWithPath: args[1]), movies = URL(fileURLWithPath: args[2])
        let out = URL(fileURLWithPath: args[3]), exeHash = try hash(URL(fileURLWithPath: args[0]))
        try files.createDirectory(at: out, withIntermediateDirectories: true)
        let kinds: [BallMethod] = [.transformer, .gru, .pinn]
        var models = [BallMethod: BallForecaster](), modelHashes = [String: String]()
        func resource(_ name: String) throws -> URL {
            let locations = [resources.appendingPathComponent("LocalStudy"), resources].map {
                $0.appendingPathComponent(name + ".mlmodelc")
            }
            guard let compiled = locations.first(where: { files.fileExists(atPath: $0.path) }),
                  let walker = files.enumerator(at: compiled, includingPropertiesForKeys: [.isRegularFileKey]) else {
                throw Failure(message: "Missing compiled model " + name)
            }
            for case let file as URL in walker {
                if try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
                    modelHashes[name + "/" + String(file.path.dropFirst(compiled.path.count + 1))] = try hash(file)
                }
            }
            return compiled
        }
        for kind in kinds { models[kind] = try BallForecaster(modelURL: resource(kind.resource!)) }
        let half = try HalfSecondForecaster(modelURL: resource("HalfSecondForecast"))
        let engine = ModelComparisonEngine(models: models, specialist: half)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let leads = [CMTime(value: 1, timescale: 2), CMTime(value: 3, timescale: 1), CMTime(value: 5, timescale: 1)]
        var adjusted = [String: Int]()
        for name in args.dropFirst(4) {
            let raw = URL(fileURLWithPath: name)
            let scan = try JSONDecoder().decode(Input.self, from: Data(contentsOf: raw))
            let movie = movies.appendingPathComponent(scan.movieFile)
            guard scan.chunkSeconds == 5, try hash(movie) == scan.movieSHA256 else { throw Failure(message: "Raw detections belong to different footage or a different chunk policy.") }
            var starts = Set(scan.trackStarts ?? [])
            var previousChunk = -1
            for row in scan.observations {
                let chunk = Int(row.time / scan.chunkSeconds)
                if chunk != previousChunk { starts.insert(row.time); previousChunk = chunk }
            }
            let boundaries = starts.sorted()
            let frames = try await assetTimes(movie)
            let corners = courts[movie.deletingPathExtension().lastPathComponent]
            let projection = corners.flatMap { CourtProjection($0, aspect: Double(scan.width) / Double(scan.height)) }
            var predictions = [Target](), attempted = [String: Int]()
            // Evaluate target times from the movie sample table alone. Only the later offline
            // grader knows which targets have a reviewed location, or when reviewed cuts occur.
            for lead in leads {
                for time in frames where time >= lead {
                    let cutoff = CMTimeSubtract(time, lead).seconds
                    attempted[String(lead.seconds), default: 0] += 1
                    let sceneStart = scan.cuts.last(where: { $0 <= cutoff }) ?? 0
                    let trackStart = boundaries.last(where: { $0 <= cutoff }) ?? sceneStart
                    let history = scan.observations.rawForecastInput(at: cutoff, sceneStart: sceneStart, trackStart: trackStart)
                    guard let anchor = history.last, let x = anchor.x, let y = anchor.y else { continue }
                    let paths = try await engine.compare(at: cutoff, observations: history, sceneStart: sceneStart)
                    if paths.values.allSatisfy(\.isEmpty) { continue }
                    var xy = ["Repeat last detection": [x, y]]
                    for kind in kinds {
                        guard let end = paths[kind]?.first(where: { $0.horizon == lead.seconds }) else { throw Failure(message: "Incomplete model batch.") }
                        xy[kind.rawValue] = [end.x, end.y]
                        guard let corners, let projection, cutoff >= (corners.start ?? 0),
                              cutoff < (corners.end ?? .infinity), lead.seconds <= 1 else { continue }
                        let marks = scan.observations.observed(since: max(sceneStart, trackStart, cutoff - 0.8), through: cutoff)
                        let flight = CourtFlight.fit(observations: Array(marks), issued: paths[kind] ?? [],
                                                     cutoff: cutoff, projection: projection)
                        if let location = flight?.location(at: end.horizon) {
                            xy[kind.rawValue] = [location.x, location.y]
                            adjusted[kind.rawValue, default: 0] += 1
                        }
                    }
                    predictions.append(Target(cutoff: cutoff, target: time.seconds, horizon: lead.seconds,
                                              anchorTime: anchor.time, historyStart: history[0].time,
                                              historyCount: history.count, xy: xy))
                }
            }
            let result = Report(movieFile: scan.movieFile, movieSHA256: scan.movieSHA256, rawSHA256: try hash(raw),
                                detectorSHA256: scan.executableSHA256, executableSHA256: exeHash, modelFilesSHA256: modelHashes,
                                frameCount: frames.count, attempted: attempted, forecasts: predictions)
            let target = out.appendingPathComponent(movie.deletingPathExtension().lastPathComponent + ".forecasts.json")
            try encoder.encode(result).write(to: target, options: .atomic)
            print("\(scan.movieFile): \(predictions.count) supported movie-frame targets across +0.5, +3 and +5 seconds.")
        }
        if !courts.isEmpty { print("Court-adjusted endpoints by model: \(adjusted)") }
    }
}

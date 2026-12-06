// Verify real per-model inference parity, simultaneous CPU execution, and selection on macOS.
import Foundation

private struct Failure: Error, CustomStringConvertible { let description: String }

private final class Timings: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [ModelComparisonTiming] = []

    func add(_ row: ModelComparisonTiming) { lock.withLock { samples.append(row) } }
    func take() -> [ModelComparisonTiming] {
        lock.withLock {
            let current = samples
            samples.removeAll(keepingCapacity: true)
            return current
        }
    }
}

@main enum CheckModelComparison {
    private struct Match: Decodable {
        struct Cutoff: Decodable { let time, frameSeconds: Double; let ball: [[Double]] }
        let name: String
        let raw: String
        let cutoffs: [Cutoff]
    }
    private struct Track: Decodable { let observations: [BallObservation]; let cuts, trackStarts: [Double] }
    private struct Batch {
        let time, scene, frameSeconds: Double
        let observations: [BallObservation]
        let expected: [[Double]]?
    }

    private static func matchBatches(_ file: String) throws -> [Batch] {
        let matches = try JSONDecoder().decode([Match].self, from: Data(contentsOf: URL(fileURLWithPath: file)))
        var batches: [Batch] = []
        for match in matches {
            let track = try JSONDecoder().decode(Track.self, from: Data(contentsOf: URL(fileURLWithPath: match.raw)))
            var starts = Set(track.trackStarts)
            var chunk = -1
            for mark in track.observations where Int(mark.time / 5) != chunk {
                chunk = Int(mark.time / 5)
                starts.insert(mark.time)
            }
            let boundaries = starts.sorted()
            for sample in match.cutoffs {
                let t = sample.time, scene = track.cuts.last(where: { $0 <= t }) ?? 0
                let start = max(scene, boundaries.last(where: { $0 <= t }) ?? scene)
                let prefix = track.observations.rawForecastInput(at: t, sceneStart: scene, trackStart: start)
                guard sample.frameSeconds > 0, sample.ball.count == 7 else { throw Failure(description: "Invalid source frame or forecast") }
                batches.append(Batch(time: t, scene: scene, frameSeconds: sample.frameSeconds,
                                     observations: prefix, expected: sample.ball))
            }
        }
        guard matches.count == 10, batches.count == 120 else { throw Failure(description: "Expected twelve distinct cutoffs on each of ten clips") }
        return batches
    }
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 2 || (args.count == 4 && args[2] == "--match-cases") else {
            throw Failure(description: "Pass the compiled model directory and optional --match-cases FILE.")
        }
        let dir = URL(fileURLWithPath: CommandLine.arguments[1])
        let known: [BallMethod] = [.gru, .pinn, .transformer]
        var models: [BallMethod: BallForecaster] = [:]
        for method in known {
            models[method] = try BallForecaster(modelURL: dir.appendingPathComponent(method.resource! + ".mlmodelc"))
        }
        let specialist = try HalfSecondForecaster(modelURL: dir.appendingPathComponent("HalfSecondForecast.mlmodelc"))
        let timings = Timings()
        let engine = ModelComparisonEngine(models: models, specialist: specialist, observer: { timings.add($0) })
        let importedEngine = ModelComparisonEngine(models: models, specialist: nil)
        let cutoff = 17.0
        let observations = [
            BallObservation(time: 14.4, x: 0.8, y: 0.7),
            BallObservation(time: 16.12, x: 0.2, y: 0.25),
            BallObservation(time: 16.32, x: nil, y: nil),
            BallObservation(time: 16.45, x: 0.35, y: 0.4),
            BallObservation(time: 16.62, x: 0.42, y: 0.48),
            BallObservation(time: 16.8, x: 0.47, y: 0.51),
            BallObservation(time: 16.88, x: nil, y: nil),
            BallObservation(time: cutoff.nextUp, x: 0, y: 1)]
        var direct = try models.mapValues { try $0.predict(at: cutoff, observations: observations) }
        let basic = try await importedEngine.compare(at: cutoff, observations: observations, sceneStart: 12)
        guard basic == direct else { throw Failure(description: "An imported model received another model's result.") }
        direct[.transformer]![1] = try specialist.predict(at: cutoff, observations: observations)!
        let one = try await engine.compare(at: cutoff, observations: observations, sceneStart: 12, methods: [.transformer])
        guard one.count == 1, one[.transformer] == direct[.transformer],
              timings.take().map(\.method) == [.transformer] else {
            throw Failure(description: "Single-model mode evaluated an extra model or skipped its specialist.")
        }
        let unsupported = try await engine.compare(at: cutoff, observations: observations, sceneStart: cutoff - 0.3)
        guard unsupported.count == 3, unsupported.values.allSatisfy(\.isEmpty), timings.take().isEmpty else {
            throw Failure(description: "A camera cut reached a model without a full second of context.")
        }
        _ = try await engine.compare(at: cutoff, observations: observations, sceneStart: 12)
        _ = timings.take()

        var simultaneous = 0, overOneCPU = 0
        var asyncBatchNS: [UInt64] = [], directBatchNS: [UInt64] = [], cpuNS: [UInt64] = []
        var activeRatios: [Double] = []
        let cases = args.count == 4 ? try matchBatches(args[3]) : Array(repeating:
            Batch(time: cutoff, scene: 12, frameSeconds: 1.0/30, observations: observations, expected: nil), count: 120)
        var deadlinesMet = 0
        for (index, batch) in cases.enumerated() {
            func sequential() throws -> [BallMethod: [ForecastPoint]] {
                let start = DispatchTime.now().uptimeNanoseconds
                var values = try models.mapValues { try $0.predict(at: batch.time, observations: batch.observations, sceneStart: batch.scene) }
                guard values.values.allSatisfy({$0.count == 7}), let early = try specialist.predict(at: batch.time, observations: batch.observations, sceneStart: batch.scene) else {
                    throw Failure(description: "Missing a scheduled model output")
                }
                values[.transformer]![1] = early
                directBatchNS.append(DispatchTime.now().uptimeNanoseconds - start)
                return values
            }
            func parallel() async throws -> [BallMethod: [ForecastPoint]] {
                let start = DispatchTime.now().uptimeNanoseconds
                let values = try await engine.compare(at: batch.time, observations: batch.observations, sceneStart: batch.scene)
                let elapsed = DispatchTime.now().uptimeNanoseconds - start
                asyncBatchNS.append(elapsed)
                if Double(elapsed) / 1e9 <= batch.frameSeconds { deadlinesMet += 1 }
                return values
            }
            let serial: [BallMethod: [ForecastPoint]], concurrent: [BallMethod: [ForecastPoint]]
            if index.isMultiple(of: 2) { serial = try sequential(); concurrent = try await parallel() }
            else { concurrent = try await parallel(); serial = try sequential() }
            let rows = timings.take()
            if let expected = batch.expected, concurrent[.transformer]?.map({[$0.x,$0.y]}) != expected {
                throw Failure(description: "Model differed from the saved match replay")
            }
            guard concurrent == serial, rows.count == 3, rows.allSatisfy({ !$0.onMainThread }) else {
                throw Failure(description: "Parallel and sequential results differed, or a model ran on the main thread.")
            }
            if rows.map(\.startNS).max()! < rows.map(\.endNS).min()!, Set(rows.map(\.threadID)).count == 3 {
                simultaneous += 1
            }
            let span = rows.map(\.endNS).max()! - rows.map(\.startNS).min()!
            let cpu = rows.map(\.threadCPUNS).reduce(0, +)
            let ratio = Double(cpu) / Double(span)
            activeRatios.append(ratio)
            cpuNS.append(cpu)
            if ratio > 1.05 { overOneCPU += 1 }
        }
        guard simultaneous > 0, overOneCPU > 0 else {
            throw Failure(description: "No measured overlapping inference or CPU usage above one core.")
        }
        func ms(_ values: [UInt64]) -> Double { Double(values.sorted()[values.count / 2]) / 1e6 }
        print("120 batches, all seven outputs identical. All three worker intervals overlapped in \(simultaneous); summed calling-thread CPU exceeded a single core by 5% in \(overOneCPU).")
        print(String(format: "Median wall %.3f ms parallel / %.3f ms direct sequential. Summed thread CPU %.3f ms, median CPU/elapsed %.2f cores.",
                     ms(asyncBatchNS), ms(directBatchNS), ms(cpuNS), activeRatios.sorted()[60]))
        if args.count == 4 {
            print(String(format: "%d/%d match batches inside one source frame. Parallel p95 %.3f ms, maximum %.3f ms.", deadlinesMet, cases.count,
                         Double(asyncBatchNS.sorted()[Int(ceil(0.95 * Double(cases.count)))-1])/1e6, Double(asyncBatchNS.max()!)/1e6))
        }
    }
}

// Compare real Core ML predictions from the same picture on independent background queues.
import Darwin
import Foundation

enum BallMethod: String, CaseIterable, Sendable {
    case transformer = "Transformer"
    case gru = "GRU"
    case pinn = "PINN"
    case history = "Match history"

    var resource: String? {
        switch self {
        case .transformer: return "LongForecast"
        case .gru: return "GRUForecast"
        case .pinn: return "PINNForecast"
        case .history: return nil
        }
    }
}

// Measurements surround only warm prediction work. CPU nanoseconds are for this calling
// thread; any work a framework sends to its own threads is outside that measurement.
struct ModelComparisonTiming: Sendable {
    let method: BallMethod
    let startNS: UInt64
    let endNS: UInt64
    let threadCPUNS: UInt64
    let threadID: UInt64
    let onMainThread: Bool
}
typealias ModelComparisonObserver = @Sendable (ModelComparisonTiming) -> Void

actor ModelComparisonEngine {
    private let lanes: [BallMethod: ModelLane]
    private var busy = false
    private var next: CheckedContinuation<Void, Error>?

    init(models: [BallMethod: BallForecaster], specialist: HalfSecondForecaster?,
         observer: ModelComparisonObserver? = nil) {
        var workers: [BallMethod: ModelLane] = [:]
        for (method, model) in models where method != .history {
            workers[method] = ModelLane(method: method, source: model,
                                        specialist: method == .transformer ? specialist : nil,
                                        observer: observer)
        }
        lanes = workers
    }

    // At most one batch and one waiting caller. A newer unstarted cutoff supersedes an older
    // unstarted one, including when a scrub issues requests faster than the models finish.
    func compare(at time: Double, observations: [BallObservation], sceneStart: Double,
                 methods: Set<BallMethod>? = nil, allowEarlyHalf: Bool = false) async throws -> [BallMethod: [ForecastPoint]] {
        try Task.checkCancellation()
        if busy {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                next?.resume(throwing: CancellationError())
                next = continuation
            }
        } else { busy = true }
        defer {
            if let continuation = next {
                next = nil
                continuation.resume()
            } else { busy = false }
        }
        try Task.checkCancellation()
        let selected = lanes.filter { methods?.contains($0.key) ?? true }
        guard let rows = BallForecaster.inputRows(at: time, observations: observations, sceneStart: sceneStart)
        else {
            guard allowEarlyHalf, selected.count == 1, let lane = selected[.transformer],
                  let partial = BallForecaster.earlyHalfRows(at: time, observations: observations, sceneStart: sceneStart)
            else { return selected.mapValues { _ in [] } }
            return [.transformer: try await lane.predict(partial, earlyHalfOnly: true)]
        }
        return try await withThrowingTaskGroup(of: (BallMethod, [ForecastPoint]).self) { group in
            for (method, lane) in selected {
                group.addTask {
                    try Task.checkCancellation()
                    return (method, try await lane.predict(rows))
                }
            }
            var output: [BallMethod: [ForecastPoint]] = [:]
            for try await (method, points) in group { output[method] = points }
            try Task.checkCancellation()
            return output
        }
    }
}

// Only its private serial queue reads or writes the two lazy worker instances. The source
// also owns the lifetime of any temporary compiled model from a user-imported package.
private final class ModelLane: @unchecked Sendable {
    private let method: BallMethod
    private let source: BallForecaster
    private let specialistSource: HalfSecondForecaster?
    private let observer: ModelComparisonObserver?
    private let queue: DispatchQueue
    private var model: BallForecaster?
    private var specialist: BallForecaster?

    init(method: BallMethod, source: BallForecaster, specialist: HalfSecondForecaster?,
         observer: ModelComparisonObserver?) {
        self.method = method
        self.source = source
        self.specialistSource = specialist
        self.observer = observer
        queue = DispatchQueue(label: "RogerNet.inference." + method.rawValue, qos: .userInitiated)
    }

    func predict(_ rows: [Float], earlyHalfOnly: Bool = false) async throws -> [ForecastPoint] {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { [self] in
                do {
                    if earlyHalfOnly {
                        if specialist == nil { specialist = try specialistSource?.workerCopy() }
                        let early = try specialist?.predict(rows: rows) ?? []
                        continuation.resume(returning: early)
                        return
                    }
                    let worker = try model ?? source.workerCopy()
                    model = worker
                    if specialist == nil { specialist = try specialistSource?.workerCopy() }
                    let start = observer == nil ? 0 : clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                    let cpu = observer == nil ? 0 : clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
                    var points = try worker.predict(rows: rows)
                    if let specialist, let i = points.firstIndex(where: { $0.horizon == 0.5 }),
                       let half = try specialist.predict(rows: rows).first {
                        points[i] = half
                    }
                    if let observer {
                        let end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                        let used = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpu
                        var threadID: UInt64 = 0
                        pthread_threadid_np(nil, &threadID)
                        observer(ModelComparisonTiming(method: method, startNS: start, endNS: end,
                                                       threadCPUNS: used, threadID: threadID,
                                                       onMainThread: Thread.isMainThread))
                    }
                    continuation.resume(returning: points)
                } catch { continuation.resume(throwing: error) }
            }
        }
    }
}

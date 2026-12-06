// Run RogerNet's seven-horizon ball forecast on observed positions on this Mac.

import CoreML
import Foundation

struct BallObservation: Codable, Equatable, Sendable {
    let time: Double
    let x: Double?
    let y: Double?

    enum CodingKeys: String, CodingKey {
        case time = "t"
        case x, y
    }

    var isVisible: Bool {
        guard let x, let y else { return false }
        return (0...1).contains(x) && (0...1).contains(y)
    }
}

struct ForecastPoint: Equatable, Sendable {
    let horizon: Double
    let x: Double
    let y: Double
}

enum ForecastModelError: LocalizedError {
    case incompatibleModel
    case invalidOutput

    var errorDescription: String? {
        switch self {
        case .incompatibleModel:
            return "Choose a RogerNet Core ML model with the seven forecast horizons from 0.2 to 5 seconds."
        case .invalidOutput:
            return "The model returned invalid ball positions."
        }
    }
}

final class BallForecaster {
    static let forecastHorizons = [0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    let horizons: [Double]
    let architecture: String
    let trainingSource: String
    private let model: MLModel
    private let compiledURL: URL
    private let temporaryModel: URL?

    init(modelURL: URL, expectedHorizons: [Double] = BallForecaster.forecastHorizons) throws {
        horizons = expectedHorizons
        // An imported .mlpackage is compiled into a temporary directory by Core ML.
        // Xcode-built apps can supply a precompiled .mlmodelc directly.
        let compiled = modelURL.pathExtension.lowercased() == "mlmodelc"
        let url = try compiled ? modelURL : MLModel.compileModel(at: modelURL)
        compiledURL = url
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly    // Tiny batch of one, full precision for scored locations.
        var keepCompiledModel = false
        defer { if !compiled && !keepCompiledModel { try? FileManager.default.removeItem(at: url) } }
        model = try MLModel(contentsOf: url, configuration: configuration)
        let description = model.modelDescription
        let input = description.inputDescriptionsByName["observations"]?.multiArrayConstraint
        let output = description.outputDescriptionsByName["positions"]?.multiArrayConstraint
        let info = description.metadata[.creatorDefinedKey] as? [String: String]
        guard input?.dataType == .float32,
              input?.shape == [1, 8, 4],
              output?.dataType == .float32,
              output?.shape == [1, NSNumber(value: expectedHorizons.count), 2],
              info?["protocol_version"] == "rogernet.ball.v1",
              let json = info?["horizons_s"]?.data(using: .utf8),
              (try? JSONDecoder().decode([Double].self, from: json)) == expectedHorizons
        else { throw ForecastModelError.incompatibleModel }
        temporaryModel = compiled ? nil : url
        architecture = info?["architecture"] ?? "Transformer"
        trainingSource = info?["training_source"] ?? "Imported model"
        keepCompiledModel = true
    }

    deinit {
        if let temporaryModel { try? FileManager.default.removeItem(at: temporaryModel) }
    }

    // A background lane retains the source model while using its own Core ML instance.
    func workerCopy() throws -> BallForecaster {
        try BallForecaster(modelURL: compiledURL, expectedHorizons: horizons)
    }

    /// Read the latest eight annotation rows, including invisible ones. The model's one-second
    /// context resets at each camera cut. A binary search keeps seeks cheap in a long movie.
    static func inputRows(at time: Double, observations: [BallObservation], sceneStart: Double) -> [Float]? {
        guard time.isFinite, sceneStart.isFinite, time - sceneStart >= 1 - 1e-5 else { return nil }
        return packedRows(at: time, observations: observations, sceneStart: sceneStart)
    }

    // The half-second specialist was separately tested on short camera histories. Long
    // forecasts, comparisons and inference through custom model packages retain the full window.
    static func earlyHalfRows(at time: Double, observations: [BallObservation], sceneStart: Double) -> [Float]? {
        let age = time - sceneStart
        guard time.isFinite, sceneStart.isFinite, age >= 0.27 - 1e-5, age < 1 - 1e-5 else { return nil }
        let past = observations.observed(since: sceneStart, through: time).filter(\.isVisible)
        let rows = past.rawForecastInput(at: time, sceneStart: sceneStart, trackStart: sceneStart)
        guard rows.count >= 3 else { return nil }
        return packedRows(at: time, observations: rows, sceneStart: sceneStart)
    }

    private static func packedRows(at time: Double, observations: [BallObservation], sceneStart: Double) -> [Float]? {
        var low = 0
        var high = observations.count
        while low < high {
            let middle = low + (high - low) / 2
            if observations[middle].time <= time {
                low = middle + 1
            } else {
                high = middle
            }
        }
        // Use the dataset's microsecond rounding tolerance only at the left edge.
        // A label even slightly later than the playback cutoff must stay hidden.
        let earliest = max(sceneStart, time - 1 - 1e-5)
        let rows = observations[max(0, low - 8)..<low].filter { $0.time >= earliest }
        guard rows.lazy.filter(\.isVisible).count >= 2 else { return nil }
        let padding: [Float] = [0, 0, 0, -1]
        var values = Array(repeating: padding, count: 8 - rows.count).flatMap { $0 }
        for row in rows {
            let t = Float(row.time - time)
            if row.isVisible, let x = row.x, let y = row.y {
                values.append(contentsOf: [Float(x), Float(y), 1, t])
            } else {
                values.append(contentsOf: [0, 0, 0, t])
            }
        }
        return values
    }

    /// Positions are fractions of the displayed frame, measured from its top left.
    /// Leave off-screen predictions intact so the view can indicate their absence.
    func predict(at time: Double, observations: [BallObservation], sceneStart: Double = 0) throws -> [ForecastPoint] {
        guard let rows = Self.inputRows(at: time, observations: observations, sceneStart: sceneStart)
        else { return [] }
        return try predict(rows: rows)
    }

    func predict(rows: [Float]) throws -> [ForecastPoint] {
        guard rows.count == 8 * 4 else { throw ForecastModelError.incompatibleModel }
        let input = try MLMultiArray(shape: [1, 8, 4], dataType: .float32)
        for (i, value) in rows.enumerated() { input[i] = NSNumber(value: value) }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["observations": MLFeatureValue(multiArray: input)])
        let result = try model.prediction(from: provider)
        guard let positions = result.featureValue(for: "positions")?.multiArrayValue,
              positions.shape == [1, NSNumber(value: horizons.count), 2] else { throw ForecastModelError.invalidOutput }
        return try horizons.enumerated().map { index, horizon in
            let x = positions[[0, NSNumber(value: index), 0]].doubleValue
            let y = positions[[0, NSNumber(value: index), 1]].doubleValue
            guard x.isFinite, y.isFinite else { throw ForecastModelError.invalidOutput }
            return ForecastPoint(horizon: horizon, x: x, y: y)
        }
    }
}

/// The frozen single-pass transformer trained specifically for half a second.
/// Its Core ML graph supplies the training-time missing mask for all five racket keypoints.
final class HalfSecondForecaster {
    private let forecaster: BallForecaster

    init(modelURL: URL) throws {
        forecaster = try BallForecaster(modelURL: modelURL, expectedHorizons: [0.5])
    }

    func workerCopy() throws -> BallForecaster { try forecaster.workerCopy() }

    func earlyPrediction(at time: Double, observations: [BallObservation], sceneStart: Double) throws -> ForecastPoint? {
        guard let rows = BallForecaster.earlyHalfRows(at: time, observations: observations, sceneStart: sceneStart) else { return nil }
        return try forecaster.predict(rows: rows).first
    }

    func predict(at time: Double, observations: [BallObservation], sceneStart: Double = 0) throws -> ForecastPoint? {
        try forecaster.predict(at: time, observations: observations, sceneStart: sceneStart).first
    }
}

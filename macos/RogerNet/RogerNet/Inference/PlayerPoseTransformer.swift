// Forecast near- and far-player joint shape from one second of native image-space pose observations.
import CoreML
import Foundation

struct PlayerPoseProjection: Equatable, Sendable {
    let horizon: Double
    let pose: PlayerPose
    let anchor: PlayerPoint
}

struct PlayerPoseForecasts: Equatable, Sendable {
    let near, far: [PlayerPoseProjection]

    // A displayed body and its foot trail must use the same issued positions. Keep the motion
    // estimate between pose horizons and gradually apply the change in foot placement there.
    func placing(_ trails: PlayerTrails, from observed: PlayerPair) -> PlayerTrails {
        let a = Self.align(trails.near, anchors: near.map { ($0.horizon, $0.anchor) }, foot: observed.near)
        let b = Self.align(trails.far, anchors: far.map { ($0.horizon, $0.anchor) }, foot: observed.far)
        return PlayerTrails(near: a, far: b)
    }

    static func align(_ path: [PlayerPrediction], anchors future: [(Double, PlayerPoint)], foot: PlayerPoint?) -> [PlayerPrediction] {
        guard let foot, path.first?.horizon == 0, future.map({ $0.0 }) == PlayerPoseTransformer.horizons else { return path }
        let anchors = [(0.0, foot)] + future
        var offsets: [(time: Double, dx: Double, dy: Double)] = []
        for (time, point) in anchors {
            guard let original = path.first(where: { $0.horizon == time }) else { return path }
            offsets.append((time, point.x - original.x, point.y - original.y))
        }
        return path.map { step in
            if let exact = anchors.first(where: { $0.0 == step.horizon })?.1 {
                return PlayerPrediction(horizon: step.horizon, x: exact.x, y: exact.y)
            }
            guard let i = offsets.firstIndex(where: { $0.time > step.horizon }), i > 0 else { return step }
            let a = offsets[i - 1], b = offsets[i]
            let t = (step.horizon - a.time) / (b.time - a.time)
            return PlayerPrediction(horizon: step.horizon, x: step.x + a.dx + t * (b.dx - a.dx),
                                    y: step.y + a.dy + t * (b.dy - a.dy))
        }
    }
}

final class PlayerPoseTransformer: @unchecked Sendable {
    static let horizons: [Double] = [0.5, 1, 3]
    static let joints: [PlayerPose.Joint] = [
        .nose, .neck, .root, .leftShoulder, .leftElbow, .leftWrist, .rightShoulder, .rightElbow, .rightWrist,
        .leftHip, .leftKnee, .leftAnkle, .rightHip, .rightKnee, .rightAnkle
    ]
    let placement: PoseFootPlacement?
    private let model: MLModel
    private let lock = NSLock()

    init(modelURL: URL) throws {
        let compiled = modelURL.pathExtension.lowercased() == "mlmodelc"
        let url = try compiled ? modelURL : MLModel.compileModel(at: modelURL)
        defer { if !compiled { try? FileManager.default.removeItem(at: url) } }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        model = try MLModel(contentsOf: url, configuration: config)
        let info = model.modelDescription
        let input = info.inputDescriptionsByName["observations"]?.multiArrayConstraint
        let output = info.outputDescriptionsByName["shapes"]?.multiArrayConstraint
        let fields = info.metadata[.creatorDefinedKey] as? [String: String]
        if let correction = fields?["foot_placement_v1"] {
            placement = try JSONDecoder().decode(PoseFootPlacement.self, from: Data(correction.utf8))
        } else { placement = nil }
        guard input?.shape == [1, 15, 18], output?.shape == [1, 3, 15, 2],
              input?.dataType == .float32, output?.dataType == .float32,
              fields?["pose_schema"] == "rogernet.pose.2d.v1",
              fields?["joint_order"] == Self.joints.map(\.rawValue).joined(separator: ","),
              fields?["horizons_s"] == "0.5,1,3" else { throw PoseForecastError.incompatibleModel }
    }

    func forecast(at time: Double, observations: [PlayerPair], sceneStart: Double) throws -> PlayerPoseForecasts {
        guard time.isFinite else { return .init(near: [], far: []) }
        let rows = observations.filter { $0.t >= max(sceneStart, time - 1.25) && $0.t <= time }
        let paths = PlayerMotion.forecast(at: time, observations: observations, sceneStart: sceneStart)
        func anchors(_ paths: [PlayerPrediction], near: Bool) -> [PlayerPrediction] {
            guard let placement else { return paths }
            return paths.map { old in
                let base = PlayerPoint(x: old.x, y: old.y)
                let p = placement.correct(base, horizon: old.horizon, near: near, at: time, rows: observations, since: sceneStart)
                return PlayerPrediction(horizon: old.horizon, x: p.x, y: p.y)
            }
        }
        return try PlayerPoseForecasts(near: predict(rows, time, \.nearPose, \.near, anchors(paths.near, near: true)),
                                       far: predict(rows, time, \.farPose, \.far, anchors(paths.far, near: false)))
    }

    private func predict(_ rows: [PlayerPair], _ time: Double, _ poseKey: KeyPath<PlayerPair, PlayerPose?>,
                         _ footKey: KeyPath<PlayerPair, PlayerPoint?>, _ footPath: [PlayerPrediction]) throws -> [PlayerPoseProjection] {
        guard let last = rows.last, time - last.t <= 0.115,
              let pose = last[keyPath: poseKey], let foot = last[keyPath: footKey],
              let scale = Self.scale(pose, foot), !footPath.isEmpty else { return [] }
        let input = try MLMultiArray(shape: [1, 15, 18], dataType: .float32)
        let inputData = input.dataPointer.bindMemory(to: Float.self, capacity: input.count)
        inputData.initialize(repeating: 0, count: input.count)
        let strides = input.strides.map(\.intValue)
        var used: [Double] = []
        for slot in 0..<6 {
            let t = last.t - Double(5 - slot) * 0.2
            guard let row = rows.min(by: { abs($0.t - t) < abs($1.t - t) }),
                  abs(row.t - t) <= 0.115, let p = row[keyPath: poseKey],
                  let f = row[keyPath: footKey], Self.scale(p, f) != nil else { continue }
            used.append(row.t)
            for (j, joint) in Self.joints.enumerated() {
                guard let point = p.joints[joint] else { continue }
                let offset = j * strides[1] + slot * 3 * strides[2]
                inputData[offset] = Float((point.x - f.x) / scale)
                inputData[offset + strides[2]] = Float((point.y - f.y) / scale)
                inputData[offset + 2 * strides[2]] = 1
            }
        }
        guard used.count >= 3, zip(used.dropFirst(), used).allSatisfy({ $0.0 - $0.1 <= 0.45 }) else { return [] }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["observations": input])
        lock.lock()
        defer { lock.unlock() }
        guard let out = try model.prediction(from: provider).featureValue(for: "shapes")?.multiArrayValue,
              out.dataType == .float32, out.shape == [1, 3, 15, 2] else {
            throw PoseForecastError.invalidOutput
        }
        return Self.horizons.enumerated().compactMap { h, horizon in
            guard let anchor = footPath.first(where: { $0.horizon == horizon }) else { return nil }
            var predicted: [PlayerPose.Joint: PlayerPoint] = [:]
            for (j, name) in Self.joints.enumerated() where pose.joints[name] != nil {
                let row = [NSNumber(value: 0), NSNumber(value: h), NSNumber(value: j)]
                let point = PlayerPoint(x: anchor.x + out[row + [0]].doubleValue * scale,
                                        y: anchor.y + out[row + [1]].doubleValue * scale)
                if point.inFrame { predicted[name] = point }
            }
            guard let estimated = PlayerPose(joints: predicted) else { return nil }
            return PlayerPoseProjection(horizon: horizon, pose: estimated, anchor: PlayerPoint(x: anchor.x, y: anchor.y))
        }
    }

    private static func scale(_ pose: PlayerPose, _ foot: PlayerPoint) -> Double? {
        guard let height = pose.joints[.neck].map({ foot.y - $0.y })
                ?? pose.joints[.root].map({ (foot.y - $0.y) * 1.85 }),
              (0.012...0.7).contains(height) else { return nil }
        return height
    }

    enum PoseForecastError: LocalizedError {
        case incompatibleModel, invalidOutput
        var errorDescription: String? {
            switch self {
            case .incompatibleModel: return "This file does not contain the RogerNet 15-joint pose transformer."
            case .invalidOutput: return "The pose transformer returned an unreadable forecast."
            }
        }
    }
}

// Optional image-space placement correction fitted separately for each player side and time horizon.
struct PoseFootPlacement: Codable {
    let weights: [String: [[Double]]]
    var interactions: [String: MotionInteractions]?

    // A player's recent movement has different implications in the middle and at the sideline.
    // Keep this expansion identical to the development fit. All 19 inputs come from the observed prefix.
    struct MotionInteractions: Codable {
        let scale: [Double]
        let weights: [[Double]]
        func basis(_ raw: [Double]) -> [Double]? {
            guard raw.count == 19, scale.count == raw.count, scale.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
            let linear = zip(raw, scale).map { $0 / $1 }
            var terms = linear
            for axis in [1, 2, 4, 5, 6, 10, 16, 18] {
                let context = min(2, max(-2, linear[axis]))
                terms.append(contentsOf: linear.dropFirst().map { $0 * context })
            }
            return terms
        }
    }

    static func features(at time: Double, rows: [PlayerPair], since scene: Double, near: Bool, base: PlayerPoint) -> [Double]? {
        let key: KeyPath<PlayerPair, PlayerPoint?> = near ? \.near : \.far
        let other: KeyPath<PlayerPair, PlayerPoint?> = near ? \.far : \.near
        let prefix = rows.filter { $0.t <= time && $0.t >= max(scene, time - 8) }
        guard let current = prefix.last, let last = current[keyPath: key] else { return nil }
        let horizontal = last.x - 0.5, vertical = last.y - (near ? 0.78 : 0.3)
        var x = [1, horizontal, vertical, horizontal * abs(horizontal), base.x - last.x, base.y - last.y]
        // Each lag uses the nearest completed observation in this shot. A missing lag contributes zero displacement.
        for lag in [0.2, 0.4, 0.8, 1.6, 3.2] {
            let when = time - lag
            let mark = prefix.filter { $0[keyPath: key] != nil && abs($0.t - when) <= 0.15 }
                .min { abs($0.t - when) < abs($1.t - when) }?[keyPath: key] ?? last
            x += [last.x - mark.x, last.y - mark.y]
        }
        let old = prefix.filter { $0.t < time - 0.5 }.compactMap { $0[keyPath: key] }
        let count = Double(max(1, old.count))
        let centre = old.isEmpty ? last : PlayerPoint(x: old.reduce(0) { $0 + $1.x } / count,
                                                       y: old.reduce(0) { $0 + $1.y } / count)
        let opponent = current[keyPath: other]
        x += [centre.x - last.x, centre.y - last.y, (opponent?.x ?? 0.5) - 0.5]
        return x
    }

    func correct(_ base: PlayerPoint, horizon: Double, near: Bool, at time: Double, rows: [PlayerPair], since scene: Double) -> PlayerPoint {
        let key = (near ? "near" : "far") + String(Int(horizon * 10))
        guard interactions?[key] != nil || weights[key] != nil,
              let raw = Self.features(at: time, rows: rows, since: scene, near: near, base: base) else { return base }
        let x: [Double], w: [[Double]]
        if let fit = interactions?[key], let terms = fit.basis(raw) {
            x = terms
            w = fit.weights
        } else if let original = weights[key] {
            x = raw
            w = original
        } else { return base }
        guard w.count == 2, w.allSatisfy({ $0.count == x.count }) else { return base }
        func delta(_ axis: Int) -> Double { zip(w[axis], x).reduce(0) { $0 + $1.0 * $1.1 } }
        let u = base.x + delta(0), v = base.y + delta(1)
        guard u.isFinite, v.isFinite else { return base }
        return PlayerPoint(x: min(1, max(0, u)), y: min(1, max(0, v)))
    }
}

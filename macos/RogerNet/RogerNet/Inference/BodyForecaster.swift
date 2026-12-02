// Forecast one player's whole body for the next second from the last second of 3D poses.
//
// Mirrors src/rogernet/motion/windows.py exactly (the Swift check replays its fixture):
//   1-2. hip_frame: every frame minus its own pelvis, turned so its own hips face +x (left hip
//        on +y, z up). Apple's 3D body pose reports frames this way, so the model learned it too.
//   3. 50 tokens of 103 numbers: 17 joint positions, their velocities in m/s ÷ 10, and time
//   4. Core ML returns each joint's move from its cutoff position, in decimetres, 50 frames ahead
import CoreML
import Foundation
import simd

/// 17 joints in RogerNet order (src/rogernet/skeleton/body.py), metres, z up.
typealias BodyPose = [SIMD3<Double>]

enum BodySkeleton {
    static let names = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine",
                        "thorax", "nose", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder",
                        "r_elbow", "r_wrist"]
    static let parents = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]
    static let bones: [(Int, Int)] = parents.enumerated().compactMap { $0.element >= 0 ? ($0.element, $0.offset) : nil }
    static let pelvis = 0, rightHip = 1, leftHip = 4, rightWrist = 16

    /// Mean distance between matching joints after removing each pose's pelvis (millimetres).
    static func shapeError(_ a: BodyPose, _ b: BodyPose) -> Double {
        let n = min(a.count, b.count)
        guard n > 0 else { return .nan }
        return (0..<n).reduce(0) { $0 + simd_distance(a[$1] - a[0], b[$1] - b[0]) } / Double(n) * 1000
    }
}

struct BodyForecast: Sendable {
    let cutoff: Double
    let fps: Double
    /// The observed second, each frame in its own hip frame (last element = the cutoff pose).
    let history: [BodyPose]
    /// The next second, one pose per frame, each in its own hip frame.
    let frames: [BodyPose]

    var observed: BodyPose { history.last ?? [] }

    func pose(after seconds: Double) -> BodyPose? {
        let index = Int((seconds * fps).rounded()) - 1
        return frames.indices.contains(index) ? frames[index] : nil
    }
}

enum BodyForecastError: LocalizedError {
    case incompatibleModel, invalidHistory, invalidOutput

    var errorDescription: String? {
        switch self {
        case .incompatibleModel: return "Choose the RogerNet body model (50 past frames of 17 joints)."
        case .invalidHistory: return "The body forecast needs one second of complete poses."
        case .invalidOutput: return "The body model returned invalid joint positions."
        }
    }
}

final class BodyForecaster {
    static let fps = 50.0
    static let prefixFrames = 50
    static let horizonFrames = 50
    static let featureCount = 17 * 3 * 2 + 1
    static let targetScale = 10.0  // decimetres per metre

    let heldOutError: [String: Double]
    let heldOutPeople: Int
    private let model: MLModel

    init(modelURL: URL) throws {
        let compiled = modelURL.pathExtension.lowercased() == "mlmodelc"
        let url = try compiled ? modelURL : MLModel.compileModel(at: modelURL)
        defer { if !compiled { try? FileManager.default.removeItem(at: url) } }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly  // one window, full float32 for scored joints
        model = try MLModel(contentsOf: url, configuration: configuration)
        let description = model.modelDescription
        let input = description.inputDescriptionsByName["history"]?.multiArrayConstraint
        let output = description.outputDescriptionsByName["displacement_dm"]?.multiArrayConstraint
        guard input?.dataType == .float32,
              input?.shape == [1, NSNumber(value: Self.prefixFrames), NSNumber(value: Self.featureCount)],
              output?.dataType == .float32,
              output?.shape == [1, NSNumber(value: Self.horizonFrames), 51]
        else { throw BodyForecastError.incompatibleModel }
        let info = description.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
        heldOutPeople = Int(info["held_out_people"] ?? "") ?? 0
        heldOutError = (info["held_out_body_error_mm"]?.data(using: .utf8))
            .flatMap { try? JSONDecoder().decode([String: Double].self, from: $0) } ?? [:]
    }

    // --- Hip frame (windows.hip_frame) ---

    /// Heading of a pose's hips; turning by it makes the hips face +x.
    static func heading(of pose: BodyPose) -> Double {
        let hips = pose[BodySkeleton.rightHip] - pose[BodySkeleton.leftHip]
        let forward = SIMD2(-hips.y, hips.x)  // (0, 0, 1) × hips
        return atan2(forward.y, forward.x)
    }

    static func hipFrame(_ pose: BodyPose) -> BodyPose {
        let heading = Self.heading(of: pose)
        let c = cos(-heading), s = sin(-heading)
        let pelvis = pose[BodySkeleton.pelvis]
        return pose.map { joint in
            let p = joint - pelvis
            return SIMD3(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
        }
    }

    // --- Network input (windows.inputs) ---

    static func features(_ centred: [BodyPose]) throws -> MLMultiArray {
        let frames = centred.count
        let array = try MLMultiArray(shape: [1, NSNumber(value: frames), NSNumber(value: featureCount)],
                                     dataType: .float32)
        let strides = array.strides.map(\.intValue)
        let data = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
        for f in 0..<frames {
            for j in 0..<17 {
                let p = centred[f][j]
                let v = f == 0 ? .zero : (p - centred[f - 1][j]) * fps / 10
                for c in 0..<3 {
                    data[f * strides[1] + (j * 3 + c) * strides[2]] = Float(p[c])
                    data[f * strides[1] + (51 + j * 3 + c) * strides[2]] = Float(v[c])
                }
            }
            data[f * strides[1] + 102 * strides[2]] = Float(Double(f - frames + 1) / Double(frames - 1))
        }
        return array
    }

    // --- Forecast ---

    /// `history`: 50 poses at 50 Hz ending at the cutoff, RogerNet axes (any heading or position;
    /// each frame is moved into its own hip frame here).
    func forecast(history: [BodyPose], cutoff: Double) throws -> BodyForecast {
        guard history.count == Self.prefixFrames,
              history.allSatisfy({ $0.count == 17 && $0.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite } })
        else { throw BodyForecastError.invalidHistory }
        let centred = history.map(Self.hipFrame)
        let input = try Self.features(centred)
        let result = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["history": input]))
        guard let out = result.featureValue(for: "displacement_dm")?.multiArrayValue else {
            throw BodyForecastError.invalidOutput
        }
        let strides = out.strides.map(\.intValue)
        let data = out.dataPointer.bindMemory(to: Float.self, capacity: out.count)
        let start = centred[centred.count - 1]
        var frames: [BodyPose] = []
        for h in 0..<Self.horizonFrames {
            var pose = start
            for j in 0..<17 {
                for c in 0..<3 {
                    pose[j][c] += Double(data[h * strides[1] + (j * 3 + c) * strides[2]]) / Self.targetScale
                }
            }
            guard pose.allSatisfy({ simd_reduce_max(simd_abs($0)) < 5 }) else { throw BodyForecastError.invalidOutput }
            frames.append(pose)
        }
        return BodyForecast(cutoff: cutoff, fps: Self.fps, history: centred, frames: frames)
    }
}

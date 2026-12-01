// Estimate player joints in a single RGB frame with the local macOS Vision models.
// stdin: big-endian UInt32 width, height, then packed RGB24 bytes. stdout: one JSON line/frame.
import CoreGraphics
import Foundation
import Vision

enum PoseError: LocalizedError {
    case invalidFrame
    var errorDescription: String? { "Incomplete or invalid RGB frame" }
}

typealias Joints = [String: [Double]]

struct Person: Encodable {
    let joints: Joints       // Frame pixels from top left, then Vision landmark confidence.
    var joints3d: Joints     // Estimated model coordinates relative to pelvis, in reference metres.
}

let joints2D: [(String, VNHumanBodyPoseObservation.JointName)] = [
    ("head", .nose), ("neck", .neck), ("root", .root),
    ("left_shoulder", .leftShoulder), ("right_shoulder", .rightShoulder),
    ("left_elbow", .leftElbow), ("right_elbow", .rightElbow),
    ("left_wrist", .leftWrist), ("right_wrist", .rightWrist),
    ("left_hip", .leftHip), ("right_hip", .rightHip),
    ("left_knee", .leftKnee), ("right_knee", .rightKnee),
    ("left_ankle", .leftAnkle), ("right_ankle", .rightAnkle)
]

@available(macOS 14, *)
func lift(_ crop: CGImage, rootInCrop root: CGPoint) throws -> Joints {
    // A fresh request for each crop prevents temporal state crossing people or frames.
    let request = VNDetectHumanBodyPose3DRequest()
    try VNImageRequestHandler(cgImage: crop).perform([request])
    let names: [(String, VNHumanBodyPose3DObservation.JointName)] = [
        ("head", .centerHead), ("neck", .centerShoulder), ("root", .root),
        ("left_shoulder", .leftShoulder), ("right_shoulder", .rightShoulder),
        ("left_elbow", .leftElbow), ("right_elbow", .rightElbow),
        ("left_wrist", .leftWrist), ("right_wrist", .rightWrist),
        ("left_hip", .leftHip), ("right_hip", .rightHip),
        ("left_knee", .leftKnee), ("right_knee", .rightKnee),
        ("left_ankle", .leftAnkle), ("right_ankle", .rightAnkle)
    ]
    // A bystander can enter a crop. Only attach 3D to a nearby 2D pelvis.
    var best: VNHumanBodyPose3DObservation?
    var distance = 0.22
    for obs in request.results ?? [] {
        guard let point = try? obs.pointInImage(.root) else { continue }
        let d = hypot(point.x - root.x, 1 - point.y - root.y)
        if d < distance { best = obs; distance = d }
    }
    guard let body = best else { return [:] }
    var out = Joints()
    for (name, key) in names {
        guard let point = try? body.recognizedPoint(key) else { continue }
        let p = point.position.columns.3
        if p.x.isFinite && p.y.isFinite && p.z.isFinite {
            out[name] = [Double(p.x), Double(p.y), Double(p.z)]
        }
    }
    return out
}

struct Detection {
    let joints: Joints
    let root: CGPoint
    let bounds: CGRect

    init?(_ observation: VNHumanBodyPoseObservation, region: CGRect) throws {
        let points = try observation.recognizedPoints(.all)
        var joints = Joints()
        var positions = [CGPoint]()
        for (name, key) in joints2D {
            guard let p = points[key], p.confidence >= 0.25,
                  (0...1).contains(p.location.x), (0...1).contains(p.location.y) else { continue }
            let x = region.minX + region.width * p.location.x
            let y = region.minY + region.height * (1 - p.location.y)
            joints[name] = [x, y, Double(p.confidence)]
            positions.append(CGPoint(x: x, y: y))
        }
        guard joints.count >= 5, let root = joints["root"] else { return nil }
        let xs = positions.map(\.x), ys = positions.map(\.y)
        let bounds = CGRect(x: xs.min()!, y: ys.min()!,
                            width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        guard bounds.height > 0, bounds.width > 0 else { return nil }
        self.bounds = bounds
        self.joints = joints
        self.root = CGPoint(x: root[0], y: root[1])
    }

    func overlaps(_ other: Detection) -> Bool {
        let radius = 0.25 * min(bounds.height, other.bounds.height)
        return hypot(root.x - other.root.x, root.y - other.root.y) <= radius
    }
}

func detect(_ image: CGImage) throws -> [Person] {
    let frame = CGRect(x: 0, y: 0, width: image.width, height: image.height)
    // In a wide, behind-baseline shot the far player is often too small in a full-frame pass.
    let far = CGRect(x: frame.width * 0.15, y: frame.height * 0.12,
                     width: frame.width * 0.7, height: frame.height * 0.39).integral
    var detections = [Detection]()
    for region in [frame, far] {
        guard let crop = image.cropping(to: region) else { continue }
        let request = VNDetectHumanBodyPoseRequest()
        try VNImageRequestHandler(cgImage: crop).perform([request])
        for observation in request.results ?? [] {
            guard let person = try Detection(observation, region: region) else { continue }
            if let i = detections.firstIndex(where: { $0.overlaps(person) }) {
                if person.joints.count > detections[i].joints.count { detections[i] = person }
            } else { detections.append(person) }
        }
    }
    return try detections.map { person in
        let length = max(person.bounds.width, person.bounds.height) * 1.55
        let box = CGRect(x: person.bounds.midX - length / 2, y: person.bounds.midY - length / 2,
                         width: length, height: length).integral.intersection(frame)
        var joints = Joints()
        if #available(macOS 14, *), let crop = image.cropping(to: box) {
            let root = CGPoint(x: (person.root.x - box.minX) / box.width,
                               y: (person.root.y - box.minY) / box.height)
            joints = try lift(crop, rootInCrop: root)
        }
        return Person(joints: person.joints, joints3d: joints)
    }
}

func readExactly(_ count: Int, eofOK: Bool = false) throws -> Data? {
    var data = Data(count: count)
    let n = data.withUnsafeMutableBytes { fread($0.baseAddress!, 1, count, stdin) }
    if n == 0 && feof(stdin) != 0 && eofOK { return nil }
    guard n == count else { throw PoseError.invalidFrame }
    return data
}

func nextImage() throws -> CGImage? {
    guard let header = try readExactly(8, eofOK: true) else { return nil }
    let (w, h) = header.withUnsafeBytes { bytes in
        (Int(bytes.loadUnaligned(as: UInt32.self).bigEndian),
         Int(bytes.loadUnaligned(fromByteOffset: 4, as: UInt32.self).bigEndian))
    }
    guard w > 0 && h > 0 && w <= 16384 && h <= 16384 && w * h <= 64_000_000,
          let data = try readExactly(w * h * 3),
          let provider = CGDataProvider(data: data as CFData),
          let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24,
                              bytesPerRow: w * 3, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: [], provider: provider, decode: nil,
                              shouldInterpolate: false, intent: .defaultIntent)
    else { throw PoseError.invalidFrame }
    return image
}

do {
    while try autoreleasepool(invoking: {
        guard let image = try nextImage() else { return false }
        var line = try JSONEncoder().encode(detect(image))
        line.append(0x0A)
        try FileHandle.standardOutput.write(contentsOf: line)
        return true
    }) {}
} catch {
    FileHandle.standardError.write(Data("Vision pose worker: \(error.localizedDescription)\n".utf8))
    exit(1)
}

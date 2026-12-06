// Compare direct and accumulated Apple Vision homographies with independently marked landmarks offline.
import CoreGraphics
import Foundation
import ImageIO
import Vision
import simd

@main enum MeasureMovingCourt {
  typealias M = simd_float3x3
  struct Sample: Encodable {
    let frame: Int
    let direct, steps: [Float]?
  }
  static func load(_ file: URL) throws -> CGImage {
    guard let src = CGImageSourceCreateWithURL(file as CFURL, nil),
      let im = CGImageSourceCreateThumbnailAtIndex(
        src, 0,
        [
          kCGImageSourceThumbnailMaxPixelSize: 640,
          kCGImageSourceCreateThumbnailFromImageAlways: true,
        ] as CFDictionary)
    else { throw CocoaError(.fileReadCorruptFile) }
    return im
  }
  static func warp(_ a: CGImage, _ b: CGImage) throws -> M {
    let q = VNHomographicImageRegistrationRequest(targetedCGImage: a)
    try VNImageRequestHandler(cgImage: b).perform([q])
    guard let m = q.results?.first?.warpTransform else { throw CocoaError(.fileReadUnknown) }
    return m
  }
  static func flat(_ m: M?) -> [Float]? {
    guard let p = m else { return nil }
    return (0..<3).flatMap { y in (0..<3).map { x in p[x][y] } }
  }
  static func main() throws {
    let root = URL(fileURLWithPath: CommandLine.arguments[1])
    let ref = try load(root.appendingPathComponent("f0.png"))
    let synthetic = try load(root.appendingPathComponent("synthetic.png"))
    let check = try warp(ref, synthetic)
    let measured = check * SIMD3(100, 100, 1)
    let checkTop = SIMD2(measured.x, measured.y) / measured.z
    // The input fixture moves top-left pixel (100,100) to (111,101) in 640x360.
    let flip = check * SIMD3(100, 260, 1)
    let checkFlipped = SIMD2(flip.x / flip.z, 360 - flip.y / flip.z)
    let expected = SIMD2<Float>(111, 101)
    FileHandle.standardError.write(
      Data(
        "Synthetic point top-left \(checkTop); bottom-left \(checkFlipped); expected \(expected)\n"
          .utf8))
    // Pick the documented coordinate convention from the known synthetic fixture alone.
    guard simd_distance(checkTop, expected) < 2 || simd_distance(checkFlipped, expected) < 2 else {
      throw CocoaError(.fileReadCorruptFile)
    }
    let useFlip = simd_distance(checkFlipped, expected) < simd_distance(checkTop, expected)
    let axes =
      useFlip
      ? M(rows: [SIMD3(1, 0, 0), SIMD3(0, -1, 360), SIMD3(0, 0, 1)]) : matrix_identity_float3x3
    let targets = Set([0, 30, 60, 80, 100, 130, 160, 190, 220, 250, 280, 310, 340])
    var prior = ref
    var total: M? = matrix_identity_float3x3
    var out = [Sample]()
    for frame in (Set(stride(from: 0, through: 340, by: 4)).union(targets)).sorted() {
      let url =
        targets.contains(frame)
        ? root.appendingPathComponent("f\(frame).png")
        : root.appendingPathComponent(String(format: "steps/s%03d.png", frame / 4))
      let image = try load(url)
      if frame > 0 {
        let step = try? warp(prior, image)
        total = total.flatMap { prev in step.map { $0 * prev } }
      }
      if targets.contains(frame) {
        let direct = try? warp(ref, image)
        out.append(
          Sample(
            frame: frame, direct: flat(direct.map { axes * $0 * axes }),
            steps: flat(total.map { axes * $0 * axes })))
      }
      prior = image
    }
    try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(out))
  }
}

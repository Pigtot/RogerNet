// Match fixed details across two views and fit their camera transform from spatially spread matches.
import AVFoundation
import CoreGraphics
import Foundation
import simd

enum CourtImageAlignment {
  typealias P = SIMD2<Double>
  struct Landmark {
    let p: P
    let bits: SIMD4<UInt64>
  }
  struct Match { let a, b: P }
  struct Result {
    let transform: simd_double3x3
    let supporting, matched: Int
    let residualPixels: Double
    func project(_ p: P) -> P? { CourtImageAlignment.project(transform, p) }
  }
  private struct Generator {
    var state: UInt32 = 8_439_124
    mutating func next() -> UInt32 {
      state = state &* 1_664_525 &+ 1_013_904_223
      return state >> 8
    }
  }
  private static let pairs: [(Int, Int, Int, Int)] = {
    var rng = Generator()
    func offset() -> Int { Int(rng.next() % 15) + Int(rng.next() % 15) - 14 }
    return (0..<256).map { _ in (offset(), offset(), offset(), offset()) }
  }()
  static func project(_ h: simd_double3x3, _ p: P) -> P? {
    let out = h * SIMD3(p.x, p.y, 1)
    guard out.z.isFinite, out.z > 0.05 else { return nil }
    let xy = P(out.x, out.y) / out.z
    return xy.x.isFinite && xy.y.isFinite ? xy : nil
  }
  // Coordinates refer to the top-left image edge, independently of the aspect-fitted movie size.
  static func features(_ cg: CGImage) -> [Landmark] {
    guard cg.width >= 100 && cg.height >= 100 else { return [] }
    let ratio = Double(cg.height) / Double(cg.width)
    var out = [Landmark]()
    for scale in [1.0, 0.84, 0.71, 0.595, 0.5] {
      let w = Int((min(640.0, Double(cg.width)) * scale).rounded())
      let h = Int((Double(w) * ratio).rounded())
      guard w > 50, h > 50, h < 1500 else { continue }
      var pix = [UInt8](repeating: 0, count: w * h)
      let read = pix.withUnsafeMutableBytes { bytes -> Bool in
        guard
          let ctx = CGContext(
            data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return false }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
      }
      guard read else { continue }
      // Box sums give both the patch-smoothed descriptor and a corner strength score.
      var blur = [Int16](repeating: 0, count: w * h)
      for y in 1..<h - 1 {
        for x in 1..<w - 1 {
          let i = y * w + x
          var s = 0
          for j in -1...1 {
            let k = i + j * w
            s += Int(pix[k - 1]) + Int(pix[k]) + Int(pix[k + 1])
          }
          blur[i] = Int16(s / 9)
        }
      }
      struct Corner { let i, s: Int }
      let tile = 18
      let nx = (w + tile - 1) / tile
      var tiles = [[Corner]](repeating: [], count: nx * ((h + tile - 1) / tile))
      for y in stride(from: 16, to: h - 16, by: 2) {
        for x in stride(from: 16, to: w - 16, by: 2) {
          var xx = 0
          var yy = 0
          var xy = 0
          for j in [-2, 0, 2] {
            for k in [-2, 0, 2] {
              let i = (y + j) * w + x + k
              let a = Int(blur[i + 1]) - Int(blur[i - 1])
              let b = Int(blur[i + w]) - Int(blur[i - w])
              xx += a * a
              yy += b * b
              xy += a * b
            }
          }
          let s = (xx * yy - xy * xy) / max(xx + yy, 1)
          guard s > 110 else { continue }
          let ti = (y / tile) * nx + x / tile
          let c = Corner(i: y * w + x, s: s)
          if tiles[ti].isEmpty || tiles[ti][0].s < s { tiles[ti] = [c] }
        }
      }
      let sorted = tiles.compactMap(\.first).sorted { $0.s == $1.s ? $0.i < $1.i : $0.s > $1.s }
      for c in sorted.prefix(430) {
        var bits = SIMD4<UInt64>.zero
        for (k, p) in pairs.enumerated() where blur[c.i + p.1 * w + p.0] < blur[c.i + p.3 * w + p.2]
        {
          bits[k >> 6] |= 1 << (k & 63)
        }
        out.append(
          Landmark(
            p: P((Double(c.i % w) + 0.5) / Double(w), (Double(c.i / w) + 0.5) / Double(h)),
            bits: bits))
      }
    }
    return out
  }
  static func estimate(_ source: [Landmark], _ target: [Landmark], aspect: Double) -> Result? {
    guard source.count >= 15, target.count >= 15, aspect > 0 else { return nil }
    let scale = P(640, 640 / aspect)
    var proposed = [Match]()
    for f in source {
      var best = 257
      var next = 257
      var at = -1
      for (i, t) in target.enumerated() {
        let v = f.bits ^ t.bits
        let d =
          v[0].nonzeroBitCount + v[1].nonzeroBitCount + v[2].nonzeroBitCount + v[3].nonzeroBitCount
        if d < best {
          if at < 0 || simd_length_squared((target[at].p - t.p) * scale) > 25 { next = best }
          best = d
          at = i
        } else if d < next && at >= 0 && simd_length_squared((target[at].p - t.p) * scale) > 25 {
          next = d
        }
      }
      if at >= 0 && best <= 65 && best * 10 < next * 8 {
        proposed.append(Match(a: f.p, b: target[at].p))
      }
    }
    // Multiple scales can rediscover the same corner. Count it only once.
    var matches = [Match]()
    for m in proposed
    where !matches.contains(where: {
      simd_length_squared(($0.a - m.a) * scale) < 16
        || simd_length_squared(($0.b - m.b) * scale) < 16
    }) { matches.append(m) }
    guard matches.count >= 12 else { return nil }
    var rng = Generator()
    var keep = [Match]()
    // A similarity seed is cheap and stable for handheld pan/zoom. A projective
    // refit below allows perspective change across the plane.
    for _ in 0..<min(2500, 60 * matches.count) {
      let a = matches[Int(rng.next()) % matches.count]
      let b = matches[Int(rng.next()) % matches.count]
      let u = (b.a - a.a) * scale
      let v = (b.b - a.b) * scale
      let n = simd_length_squared(u)
      guard n > 35 * 35 else { continue }
      let c = simd_dot(u, v) / n
      let s = (u.x * v.y - u.y * v.x) / n
      guard c > 0.50, c < 1.95, abs(s) < 0.35 else { continue }
      let used = matches.filter { m in
        let z = (m.a - a.a) * scale
        return simd_length_squared(P(c * z.x - s * z.y, s * z.x + c * z.y) - (m.b - a.b) * scale)
          < 36
      }
      if used.count > keep.count { keep = used }
    }
    guard keep.count >= 12 else { return nil }
    func solve(_ rows: [Match]) -> simd_double3x3? {
      var a = Array(repeating: [Double](repeating: 0, count: 9), count: 8)
      for m in rows {
        let x = m.a.x
        let y = m.a.y
        let u = m.b.x
        let v = m.b.y
        for r in [[x, y, 1, 0, 0, 0, -x * u, -y * u, u], [0, 0, 0, x, y, 1, -x * v, -y * v, v]] {
          for i in 0..<8 { for j in 0...8 { a[i][j] += r[i] * r[j] } }
        }
      }
      for i in 0..<8 {
        let p = (i..<8).max { abs(a[$0][i]) < abs(a[$1][i]) }!
        guard abs(a[p][i]) > 1e-8 else { return nil }
        a.swapAt(i, p)
        let v = a[i][i]
        for k in i...8 { a[i][k] /= v }
        for j in 0..<8 where j != i {
          let q = a[j][i]
          for k in i...8 { a[j][k] -= q * a[i][k] }
        }
      }
      let q = a.map { $0[8] }
      return simd_double3x3(rows: [
        SIMD3(q[0], q[1], q[2]), SIMD3(q[3], q[4], q[5]), SIMD3(q[6], q[7], 1),
      ])
    }
    for tolerance in [5.0, 3.3, 2.3] {
      guard let h = solve(keep) else { return nil }
      keep = matches.filter { m in
        project(h, m.a).map { simd_length(($0 - m.b) * scale) < tolerance } ?? false
      }
      if keep.count < 12 { return nil }
    }
    let xs = keep.map { $0.a.x }
    let ys = keep.map { $0.a.y }
    guard keep.count >= max(12, matches.count / 5), xs.max()! - xs.min()! > 0.35,
      ys.max()! - ys.min()! > 0.27,
      let h = solve(keep)
    else { return nil }
    // Reject a warp that folds the image or maps its horizon through the playing area.
    let corners = [P(0, 0), P(1, 0), P(1, 1), P(0, 1)].compactMap { project(h, $0) }
    guard corners.count == 4 else { return nil }
    for i in 0..<4 {
      let u = corners[(i + 1) % 4] - corners[i]
      let v = corners[(i + 2) % 4] - corners[(i + 1) % 4]
      guard u.x * v.y - u.y * v.x > 0.15, simd_length(u) < 2.5 else { return nil }
    }
    let errors = keep.compactMap { m in project(h, m.a).map { simd_length(($0 - m.b) * scale) } }
      .sorted()
    return Result(
      transform: h, supporting: keep.count, matched: matches.count,
      residualPixels: errors[errors.count / 2])
  }
}

extension CourtImageAlignment {
  // Both source frames must already have been displayed by the issue time. The
  // caller previews the result over the paint before committing a new court.
  static func follow(
    _ base: CourtCorners, in url: URL, at cutoff: Double,
    frameDuration: Double, aspect: Double
  ) async throws -> CourtCorners? {
    let reference = base.referenceTime ?? base.start ?? 0
    guard reference.isFinite, reference >= 0, reference < cutoff else { return nil }
    let frames = AVAssetImageGenerator(asset: AVURLAsset(url: url))
    frames.appliesPreferredTrackTransform = true
    frames.requestedTimeToleranceAfter = .zero
    frames.requestedTimeToleranceBefore = .zero
    func read(_ time: Double) async throws -> [Landmark]? {
      try Task.checkCancellation()
      let image = try await frames.image(at: CMTime(seconds: time, preferredTimescale: 1_000_000))
      let actual = image.actualTime.seconds
      guard actual.isFinite, actual <= time + 0.000002, time - actual <= frameDuration + 0.001
      else { return nil }
      return features(image.image)
    }
    guard let a = try await read(reference), let b = try await read(cutoff) else { return nil }
    try Task.checkCancellation()
    guard let result = estimate(a, b, aspect: aspect) else { return nil }
    let p = base.corners.compactMap { result.project(P($0.x, $0.y)) }
    guard p.count == 4, p.contains(where: { (0...1).contains($0.x) && (0...1).contains($0.y) })
    else { return nil }
    let candidate = CourtCorners(
      corners: p.map { .init(x: $0.x, y: $0.y) }, serviceLines: base.serviceLines,
      start: base.start, end: base.end, referenceTime: cutoff, sha256: base.sha256)
    return CourtProjection(candidate, aspect: aspect) == nil ? nil : candidate
  }
}

// Score a live video frame from its color and two strictly earlier changes in brightness.
import AVFoundation
import Accelerate
import CoreML
import Foundation

struct HeatmapPeak: Codable {
  let x, y, score: Double
  var treeX, treeY, treeScore: Double?
}

struct HeatmapFrame: Codable {
  let time: Double
  let cut: Bool
  let peaks: [HeatmapPeak]
}

actor VideoBallHeatmapScanner {
  private static let width = 640, height = 360
  private let modelURL: URL
  private let compensateCameraMotion: Bool
  private let units: MLComputeUnits
  private var loaded: (model: MLModel, input: MLMultiArray, provider: MLDictionaryFeatureProvider)?
  #if arch(arm64)
  private static let values = (0..<256).map { Float16(Float($0) / 127.5 - 1).bitPattern }
  #else
  // Swift's native Float16 is unavailable on Intel Macs. vImage writes the same IEEE half bits.
  private static let values: [UInt16] = {
    var normalized = (0..<256).map { Float($0) / 127.5 - 1 }
    var table = [UInt16](repeating: 0, count: normalized.count)
    normalized.withUnsafeMutableBytes { floats in
      table.withUnsafeMutableBytes { halves in
        var source = vImage_Buffer(data: floats.baseAddress, height: 1, width: 256, rowBytes: floats.count)
        var destination = vImage_Buffer(data: halves.baseAddress, height: 1, width: 256, rowBytes: halves.count)
        _ = vImageConvert_PlanarFtoPlanar16F(&source, &destination, vImage_Flags(kvImageNoFlags))
      }
    }
    return table
  }()
  #endif

  init(modelURL: URL, units: MLComputeUnits = .all, compensateCameraMotion: Bool = true) {
    self.compensateCameraMotion = compensateCameraMotion
    self.modelURL = modelURL
    self.units = units
  }

  private func load() throws {
    guard loaded == nil else { return }
    let needsCompile = modelURL.pathExtension != "mlmodelc"
    let compiled = try needsCompile ? MLModel.compileModel(at: modelURL) : modelURL
    defer { if needsCompile { try? FileManager.default.removeItem(at: compiled) } }
    let config = MLModelConfiguration()
    config.computeUnits = units
    let model = try MLModel(contentsOf: compiled, configuration: config)
    let spec = model.modelDescription
    guard let source = spec.inputDescriptionsByName["movie"]?.multiArrayConstraint,
      source.shape == [1, 5, 360, 640], source.dataType == .float16,
      spec.outputDescriptionsByName["heat"]?.multiArrayConstraint?.shape == [1, 180, 320]
    else {
      throw HeatmapError.schema
    }
    let input = try MLMultiArray(shape: source.shape, dataType: .float16)
    guard input.strides.map(\.intValue) == [1_152_000, 230400, 640, 1] else {
      throw HeatmapError.schema
    }
    let provider = try MLDictionaryFeatureProvider(dictionary: [
      "movie": MLFeatureValue(multiArray: input)
    ])
    loaded = (model, input, provider)
  }

  private func resize(_ buffer: CVPixelBuffer) throws -> (y: [UInt8], uv: [UInt8]) {
    let w = Self.width
    let h = Self.height
    guard CVPixelBufferGetPlaneCount(buffer) == 2,
      CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess
    else { throw HeatmapError.pixelFormat }
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let lum = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
      let color = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)
    else { throw HeatmapError.pixelFormat }
    let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
    let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
    let pitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    let uvPitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
    var y = [UInt8](repeating: 0, count: w * h)
    var uv = [UInt8](repeating: 0, count: 2 * w * h)
    if width == w * 3 && height == h * 3 {
      // Area filtering matters: a far-court ball may occupy only a few source pixels.
      let l = lum.assumingMemoryBound(to: UInt8.self)
      let c = color.assumingMemoryBound(to: UInt8.self)
      y.withUnsafeMutableBufferPointer { yDest in
        uv.withUnsafeMutableBufferPointer { uvDest in
          let dest = yDest.baseAddress!
          let chroma = uvDest.baseAddress!
          for row in 0..<h {
            let first = l + (3 * row) * pitch
            let second = first + pitch
            let third = second + pitch
            let colorRow = c + (3 * row / 2) * uvPitch
            let wy = row % 2 == 0 ? 2 : 1
            for x in 0..<w {
              let i = 3 * x
              let j = row * w + x
              let a = Int(first[i]) + Int(first[i + 1]) + Int(first[i + 2])
              let b = Int(second[i]) + Int(second[i + 1]) + Int(second[i + 2])
              let d = Int(third[i]) + Int(third[i + 1]) + Int(third[i + 2])
              dest[j] = UInt8((a + b + d + 4) / 9)
              let p = (3 * x / 2) * 2
              let wx = x % 2 == 0 ? 2 : 1
              for k in 0..<2 {
                let top = Int(colorRow[p + k]) * wx + Int(colorRow[p + 2 + k]) * (3 - wx)
                let bot =
                  Int(colorRow[uvPitch + p + k]) * wx + Int(colorRow[uvPitch + p + 2 + k])
                  * (3 - wx)
                chroma[2 * j + k] = UInt8((top * wy + bot * (3 - wy) + 4) / 9)
              }
            }
          }
        }
      }
    } else {
      var ySource = vImage_Buffer(
        data: lum, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: pitch
      )
      var cSource = vImage_Buffer(
        data: color, height: vImagePixelCount(CVPixelBufferGetHeightOfPlane(buffer, 1)),
        width: vImagePixelCount(CVPixelBufferGetWidthOfPlane(buffer, 1)), rowBytes: uvPitch)
      let yError = y.withUnsafeMutableBytes { dest in
        var target = vImage_Buffer(
          data: dest.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w),
          rowBytes: w)
        return vImageScale_Planar8(&ySource, &target, nil, vImage_Flags(kvImageNoFlags))
      }
      let uvError = uv.withUnsafeMutableBytes { dest in
        var target = vImage_Buffer(
          data: dest.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w),
          rowBytes: 2 * w)
        return vImageScale_CbCr8(&cSource, &target, nil, vImage_Flags(kvImageNoFlags))
      }
      guard yError == kvImageNoError && uvError == kvImageNoError else {
        throw HeatmapError.pixelFormat
      }
    }
    return (y, uv)
  }

  private func peaks(_ y: [UInt8], _ uv: [UInt8], previous: [UInt8], earlier: [UInt8]) throws
    -> [HeatmapPeak]
  {
    guard let (model, input, provider) = loaded else { throw HeatmapError.schema }
    let n = Self.width * Self.height
    let lut = Self.values
    let pointer = input.dataPointer.assumingMemoryBound(to: UInt16.self)
    for i in 0..<n {
      let value = Int(y[i])
      pointer[i] = lut[value]
      pointer[n + i] = lut[Int(uv[2 * i])]
      pointer[2 * n + i] = lut[Int(uv[2 * i + 1])]
      pointer[3 * n + i] = lut[max(0, min(255, value - Int(previous[i]) + 128))]
      pointer[4 * n + i] = lut[max(0, min(255, value - Int(earlier[i]) + 128))]
    }
    guard
      let logits = try model.prediction(from: provider).featureValue(for: "heat")?.multiArrayValue,
      logits.dataType == .float32, logits.strides[2].intValue == 1
    else { throw HeatmapError.schema }
    let heat = logits.dataPointer.assumingMemoryBound(to: Float.self)
    let stride = logits.strides[1].intValue
    let h = Self.height / 2
    let w = Self.width / 2
    // Keep the best cell per 4x4 patch, then discard neighbors from the same bright spot.
    var cells: [(i: Int, v: Float)] = []
    for row in Swift.stride(from: 0, to: h, by: 4) {
      for column in Swift.stride(from: 0, to: w, by: 4) {
        var best = -Float.infinity
        var index = 0
        for y in row..<row + 4 {
          for x in column..<column + 4 {
            let score = heat[y * stride + x]
            if score > best {
              best = score
              index = y * w + x
            }
          }
        }
        if best > -4 { cells.append((index, best)) }
      }
    }
    cells.sort { $0.v == $1.v ? $0.i < $1.i : $0.v > $1.v }
    var accepted: [(x: Int, y: Int, v: Float)] = []
    for cell in cells {
      let x = cell.i % w
      let y = cell.i / w
      if !accepted.contains(where: { abs($0.x - x) <= 3 && abs($0.y - y) <= 3 }) {
        accepted.append((x, y, cell.v))
        if accepted.count == 12 { break }
      }
    }
    return accepted.map {
      .init(x: Double($0.x) / Double(w), y: Double($0.y) / Double(h), score: Double($0.v))
    }
  }

  func scan(
    url: URL, from start: Double, duration: Double, ranker: BallAppearanceRanker? = nil,
    rescue: Bool = false, onProgress: ((Double) async -> Void)? = nil,
    onFrame: (HeatmapFrame) throws -> Void
  ) async throws {
    try load()
    let asset = AVURLAsset(url: url)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
      throw HeatmapError.video
    }
    let reader = try AVAssetReader(asset: asset)
    reader.timeRange = CMTimeRange(
      start: CMTime(seconds: start, preferredTimescale: 60000),
      duration: CMTime(seconds: duration, preferredTimescale: 60000))
    let out = AVAssetReaderTrackOutput(
      track: track,
      outputSettings: [
        String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
      ])
    out.alwaysCopiesSampleData = false
    guard reader.canAdd(out) else { throw HeatmapError.video }
    reader.add(out)
    guard reader.startReading() else { throw reader.error ?? HeatmapError.video }
    defer { reader.cancelReading() }
    var past: [(time: Double, y: [UInt8], buffer: CVPixelBuffer, pan: PanAlignedLuma?)] = []
    var cadence = BallScanCadence()
    while let sample = out.copyNextSampleBuffer() {
      try Task.checkCancellation()
      let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
      guard t >= start, t < start + duration, let buf = CMSampleBufferGetImageBuffer(sample)
      else { continue }
      try autoreleasepool {
        let current = try resize(buf)
        let pan = compensateCameraMotion ? PanAlignedLuma(current.y, width: Self.width, height: Self.height) : nil
        defer {
          past.append((t, current.y, buf, pan))
          while past.count > 1 && past[1].time <= t - 0.1 { past.removeFirst() }
        }
        guard let previous = past.last?.y, let older = past.first?.y else { return }
        var difference = 0
        var count = 0
        var changed = 0
        for i in stride(from: 0, to: current.y.count, by: 431) {
          let delta = abs(Int(current.y[i]) - Int(previous[i]))
          difference += delta
          count += 1
          if delta > 23 { changed += 1 }
        }
        if difference > count * 43 || (difference > count * 30 && changed * 10 > count * 6) {
          past.removeAll()
          try onFrame(.init(time: t, cut: true, peaks: []))
        } else {
          // Compare brightness at the same background location. The current color,
          // identity association and all published ball coordinates stay in the displayed frame.
          let p: [UInt8], o: [UInt8]
          if let pan, let last = past.last?.pan, let first = past.first?.pan {
            p = pan.aligned(last)
            o = past.count == 1 ? p : pan.aligned(first)
          } else { p = previous; o = older }
          var choices = try peaks(current.y, current.uv, previous: p, earlier: o)
          if let ranker, let seen = past.last, let base = past.first,
            let now = BallImage(buf), let prev = BallImage(seen.buffer),
            let older = BallImage(base.buffer),
            now.width == prev.width, now.height == prev.height, now.width == older.width,
            now.height == older.height
          {
            for i in choices.indices {
              if let result = now.guidedScore(
                x: choices[i].x, y: choices[i].y, previous: prev, earlier: older, model: ranker)
              {
                choices[i].treeX = result.x
                choices[i].treeY = result.y
                choices[i].treeScore = result.score
              }
            }
            // Search the wider scene only when the two local appearance measurements offer weak support.
            var best = -Double.infinity
            for choice in choices {
              let cnn = (choice.score - 1.0) * 4.0
              best = max(best, cnn + 0.6 * (choice.treeScore ?? -6.0))
            }
            if rescue && best < 3.8 {
              let field = now.proposals(previous: prev, older: older, ranker: ranker)
              let scores = field.map { ($0, Double(ranker.score($0.features))) }.sorted {
                $0.1 > $1.1
              }
              for (other, logit) in scores.prefix(10) where logit > -2 {
                let x = Double(other.x)
                let y = Double(other.y)
                if choices.contains(where: {
                  hypot(($0.x - x) * Double(now.width), ($0.y - y) * Double(now.height)) < 12
                }) {
                  continue
                }
                choices.append(.init(x: x, y: y, score: 0.95, treeX: x, treeY: y, treeScore: logit))
              }
            }
          }
          try onFrame(.init(time: t, cut: false, peaks: choices))
        }
      }
      if let onProgress, cadence.reached(t) { await onProgress(t) }
    }
    if reader.status == .failed { throw reader.error ?? HeatmapError.video }
    try Task.checkCancellation()
    if let onProgress, let last = cadence.unpublishedEnd { await onProgress(last) }
  }
  /// This pass uses only the movie pixels through each returned observation. Measurements are in the displayed orientation.
  func track(url: URL, from start: Double, duration: Double, ranker: BallAppearanceRanker,
             progress: BallScanProgress? = nil)
    async throws -> BallScan
  {
    guard start.isFinite, start >= 0, duration.isFinite, duration > 0 else {
      throw HeatmapError.video
    }
    let asset = AVURLAsset(url: url)
    guard let video = try await asset.loadTracks(withMediaType: .video).first else {
      throw HeatmapError.video
    }
    let size = try await video.load(.naturalSize)
    guard BallAppearanceRanker.supports(width: size.width, height: size.height) else {
      return try await VisionBallScanner.scan(movieURL: url, from: start, duration: duration,
                                              appearanceModel: nil, progress: progress)
    }
    let transform = try await video.load(.preferredTransform)
    let displayed = CGRect(origin: .zero, size: size).applying(transform).standardized
    guard displayed.width > 0 && displayed.height > 0 else { throw HeatmapError.video }
    var result = BallScan()
    var tracker = RankedBallTracks()
    let onProgress: ((Double) async -> Void)? = progress.map { callback in
      { time in await callback(result, time) }
    }
    try await scan(url: url, from: start, duration: duration, ranker: ranker, rescue: true,
                   onProgress: onProgress) {
      frame in
      if frame.cut {
        tracker = RankedBallTracks()
        result.cuts.append(frame.time)
        return
      }
      let candidates = frame.peaks.map { peak in
        let hasSupport = (peak.treeScore ?? -.infinity) > 0
        let x = hasSupport ? peak.treeX ?? peak.x : peak.x
        let y = hasSupport ? peak.treeY ?? peak.y : peak.y
        let logit = (peak.score - 1.1) * 3.0 + 0.7 * (peak.treeScore ?? 0)
        return (point: SIMD2(x, y), logit: logit)
      }
      guard
        let fix = tracker.observe(
          candidates, at: frame.time, width: Int(size.width), height: Int(size.height))
      else { return }
      let p = CGPoint(x: fix.xy.x * size.width, y: fix.xy.y * size.height).applying(transform)
      let observation = BallObservation(
        time: frame.time, x: (p.x - displayed.minX) / displayed.width,
        y: (p.y - displayed.minY) / displayed.height)
      if observation.isVisible {
        result.observations.append(observation)
        if fix.starts { result.trackStarts.append(frame.time) }
      }
    }
    return result
  }

  private enum HeatmapError: Error { case schema, video, pixelFormat }
}

// Estimate the translation of the background so a pan does not light up every court line.

struct PanAlignedLuma {
  let full: [UInt8]
  let small: [UInt8]
  let w, h, sw, sh: Int

  init(_ pixels: [UInt8], width: Int, height: Int) {
    full = pixels
    w = width
    h = height
    sw = width / 4
    sh = height / 4
    precondition(pixels.count == w * h && sw >= 40 && sh >= 35)
    var b = [UInt8](repeating: 0, count: sw * sh)
    for y in 0..<sh {
      for x in 0..<sw {
        let i = (y * 4) * w + x * 4
        b[y * sw + x] = UInt8(
          (Int(pixels[i]) + Int(pixels[i + 2]) + Int(pixels[i + 2 * w]) + Int(pixels[i + 2 * w + 2]))
            / 4)
      }
    }
    small = b
  }

  // For a current pixel (x,y), return its location in the earlier image as (x+dx,y+dy).
  func offset(to old: Self) -> SIMD2<Int>? {
    guard w == old.w && h == old.h else { return nil }
    typealias P = SIMD2<Int>
    var patches = [(P, P)]()
    let search = 8
    for ky in 1...5 {
      let y = 12 + (sh - 24) * ky / 6
      for kx in 1...8 {
        let x = 12 + (sw - 24) * kx / 9
        var low = 255
        var high = 0
        for j in -2...2 {
          for i in -2...2 {
            let v = Int(small[(y + j) * sw + x + i])
            low = min(low, v)
            high = max(high, v)
          }
        }
        if high - low < 23 { continue }
        var best = Int.max
        var next = Int.max
        var pick = P.zero
        var costs = [Int]()
        costs.reserveCapacity(289)
        for dy in -search...search {
          for dx in -search...search {
            var cost = 0
            for j in -2...2 {
              for i in -2...2 {
                let a = (y + j) * sw + x + i
                cost += min(40, abs(Int(small[a]) - Int(old.small[a + dy * sw + dx])))
              }
            }
            costs.append(cost)
            if cost < best {
              best = cost
              pick = P(dx, dy)
            }
          }
        }
        guard best <= 25 * 14 else { continue }
        for dy in -search...search {
          for dx in -search...search where abs(dx - pick.x) > 1 || abs(dy - pick.y) > 1 {
            next = min(next, costs[(dy + search) * (2 * search + 1) + dx + search])
          }
        }
        if best + 20 <= next { patches.append((P(x * 4, y * 4), pick)) }
      }
    }
    guard patches.count >= 5 else { return nil }
    let mx = patches.map { $0.1.x }.sorted()[patches.count / 2]
    let my = patches.map { $0.1.y }.sorted()[patches.count / 2]
    let support = patches.filter { abs($0.1.x - mx) <= 1 && abs($0.1.y - my) <= 1 }
    guard support.count >= max(5, (patches.count * 3 + 4) / 5) else { return nil }
    func residual(_ dx: Int, _ dy: Int) -> Int {
      var cost = 0
      for (p, _) in support {
        for j in -2...2 {
          for i in -2...2 {
            let a = (p.y + j * 2) * w + p.x + i * 2
            cost += min(40, abs(Int(full[a]) - Int(old.full[a + dy * w + dx])))
          }
        }
      }
      return cost
    }
    let initial = residual(0, 0)
    var error = initial
    var fine = P.zero
    for dy in (4 * my - 3)...(4 * my + 3) {
      for dx in (4 * mx - 3)...(4 * mx + 3) {
        let cost = residual(dx, dy)
        if cost < error {
          error = cost
          fine = P(dx, dy)
        }
      }
    }
    guard fine != .zero, error * 10 < initial * 8, initial - error >= support.count * 25 else {
      return nil
    }
    return fine
  }

  func aligned(_ old: Self) -> [UInt8] {
    guard let shift = offset(to: old) else { return old.full }
    let x0 = max(0, -shift.x)
    let x1 = min(w, w - shift.x)
    var copy = full  // New content at the boundary has no measured temporal difference.
    copy.withUnsafeMutableBufferPointer { dest in
      old.full.withUnsafeBufferPointer { source in
        for y in max(0, -shift.y)..<min(h, h - shift.y) {
          dest.baseAddress!.advanced(by: y * w + x0).update(
            from: source.baseAddress!.advanced(by: (y + shift.y) * w + x0 + shift.x), count: x1 - x0
          )
        }
      }
    }
    return copy
  }
}

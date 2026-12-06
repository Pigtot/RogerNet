// Exercise exact signed offsets, unchanged static pixels, moving subjects and exposed borders.
import Foundation

@main enum CheckPanLuma {
  static func main() {
    let w = 640
    let h = 360
    var seed: UInt32 = 321
    var cells = [UInt8]()
    for _ in 0..<(w * h / 16) {
      seed = seed &* 1_664_525 &+ 1_013_904_223
      cells.append(UInt8(truncatingIfNeeded: seed >> 23))
    }
    // Interpolate the texture to emulate an optically sampled background. A block
    // pattern locked to the thumbnail grid aliases under a one-pixel pan.
    let field: [UInt8] = (0..<w * h).map { i in
      let x = i % w
      let y = i / w
      let tx = x % 8
      let ty = y % 8
      let base = (y / 8) * (w / 8 + 1) + x / 8
      func blend(_ j: Int) -> Int { (8 - tx) * Int(cells[j]) + tx * Int(cells[j + 1]) }
      return UInt8(((8 - ty) * blend(base) + ty * blend(base + w / 8 + 1)) / 64)
    }
    let a = PanAlignedLuma(field, width: w, height: h)
    precondition(a.offset(to: a) == nil && a.aligned(a) == field)
    for (dx, dy) in [(5, -3), (-13, 7), (3, 10)] {
      var b = [UInt8](repeating: 111, count: w * h)
      for y in 0..<h {
        for x in 0..<w where x - dx >= 0 && x - dx < w && y - dy >= 0 && y - dy < h {
          b[y * w + x] = field[(y - dy) * w + x - dx]
        }
      }
      for y in 100..<145 { for x in 175..<210 { b[y * w + x] = 244 } }
      let now = PanAlignedLuma(b, width: w, height: h)
      precondition(now.offset(to: a) == SIMD2(-dx, -dy))
      let past = now.aligned(a)
      precondition(past[180 * w + 320] == b[180 * w + 320] && past[110 * w + 196] != 244)
      precondition(past[0] == b[0])
    }
    let flat = PanAlignedLuma([UInt8](repeating: 70, count: w * h), width: w, height: h)
    precondition(flat.offset(to: a) == nil && flat.aligned(a) == field)
    print(
      "Three signed shifts, moving foreground, static view, border and textureless fallback passed."
    )
  }
}

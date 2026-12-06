// Export a camera transform for each unmarked pair of frames, including cross-match controls.
import Foundation
import ImageIO

@main enum MeasureCourtPairs {
  struct Row: Encodable {
    let source, target: String
    let h: [Double]?
    let support: Int?
  }
  static func main() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    guard args.count.isMultiple(of: 2) && !args.isEmpty else { throw CocoaError(.fileReadUnknown) }
    var rows = [Row]()
    func load(_ path: String) throws -> CGImage {
      guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
        let im = CGImageSourceCreateImageAtIndex(source, 0, nil)
      else { throw CocoaError(.fileReadCorruptFile) }
      return im
    }
    for i in stride(from: 0, to: args.count, by: 2) {
      let a = try load(args[i])
      let b = try load(args[i + 1])
      let candidate = CourtImageAlignment.estimate(
        CourtImageAlignment.features(a), CourtImageAlignment.features(b),
        aspect: Double(b.width) / Double(b.height))
      let h = candidate.map { v in (0..<3).flatMap { y in (0..<3).map { x in v.transform[x][y] } } }
      rows.append(
        Row(
          source: (args[i] as NSString).lastPathComponent,
          target: (args[i + 1] as NSString).lastPathComponent, h: h, support: candidate?.supporting)
      )
    }
    try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(rows))
  }
}

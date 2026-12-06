// Compare the app's half-second forecast with the research checkpoint on raw timed marks.
import Foundation

private struct Case: Decodable {
    let name: String
    let cutoff: Double
    let sceneStart: Double
    let marks: [BallObservation]
    let expectedPixels: [Double]?
}

@main enum CheckHalfSecond {
    static func main() throws {
        let model = try HalfSecondForecaster(modelURL: URL(fileURLWithPath: CommandLine.arguments[1]))
        let cases = try JSONDecoder().decode([Case].self, from: FileHandle.standardInput.readDataToEndOfFile())
        var maxError = 0.0
        var predicted = 0
        for item in cases {
            let result = try model.predict(at: item.cutoff, observations: item.marks, sceneStart: item.sceneStart)
            switch (result, item.expectedPixels) {
            case (nil, nil):
                continue
            case let (point?, pixels?) where point.horizon == 0.5 && pixels.count == 2:
                let error = max(abs(point.x * 1920 - pixels[0]), abs(point.y * 1080 - pixels[1]))
                guard error < 0.01 else {
                    throw Mismatch(detail: "\(item.name) differs from PyTorch by \(error) pixels.")
                }
                predicted += 1
                maxError = max(error, maxError)
            default:
                throw Mismatch(detail: "\(item.name) differs from PyTorch on prefix eligibility or output shape.")
            }
        }
        print("Swift/PyTorch half-second parity: \(predicted) forecasts, \(cases.count - predicted) unsupported prefixes, maximum coordinate difference \(maxError) px.")
    }
}

private struct Mismatch: Error, CustomStringConvertible {
    let detail: String
    var description: String { detail }
}

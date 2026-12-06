// Write the actual bundled Transformer and half-second specialist outputs on a float32 batch of native inputs.
import Foundation
@main enum ExportBallPrefixPredictions {
    static func main() throws {
        let args = Array(CommandLine.arguments.dropFirst().map { URL(fileURLWithPath: $0) })
        guard args.count == 3 else { throw CocoaError(.fileReadInvalidFileName) }
        let long = try BallForecaster(modelURL: args[0].appendingPathComponent("LongForecast.mlmodelc"))
        let half = try HalfSecondForecaster(modelURL: args[0].appendingPathComponent("HalfSecondForecast.mlmodelc")).workerCopy()
        let bytes = try Data(contentsOf: args[1])
        let rows = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard rows.count % 32 == 0 else { throw CocoaError(.fileReadCorruptFile) }
        var predictions: [Float] = []
        for i in stride(from: 0, to: rows.count, by: 32) {
            let x = Array(rows[i..<(i+32)])
            var outputs = try long.predict(rows: x)
            outputs[1] = try half.predict(rows: x)[0]
            predictions += outputs.flatMap { [Float($0.x),Float($0.y)] }
        }
        let data = predictions.withUnsafeBytes { Data($0) }
        try data.write(to:args[2],options:.atomic)
        print(rows.count/32, "native seven-horizon predictions")
    }
}

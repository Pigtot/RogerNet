// Check the app's real Core ML outputs against the Python export and exercise seek boundaries.
import Foundation

private struct Reference: Decodable {
    let example_input: [[Double]]
    let example_output: [[Double]]
}

@main
enum CheckForecast {
    static func main() throws {
        guard CommandLine.arguments.count == 3 else {
            throw CheckError("Pass a .mlmodelc or .mlpackage and its verification.json.")
        }
        let model = try BallForecaster(modelURL: URL(fileURLWithPath: CommandLine.arguments[1]))
        let reference = try JSONDecoder().decode(Reference.self, from:
            Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
        let cutoff = 5.0
        let past = reference.example_input.filter { $0[2] == 1 || $0[3] != -1 }.map { row in
            BallObservation(time: cutoff + row[3], x: row[2] == 1 ? row[0] : nil, y: row[2] == 1 ? row[1] : nil)
        }
        let forecast = try model.predict(at: cutoff, observations: past)
        guard forecast.count == reference.example_output.count else { throw CheckError("Missing horizons.") }
        for (point, expected) in zip(forecast, reference.example_output) {
            // A hundredth of one source pixel leaves room for float32 kernel differences across chips.
            guard abs(point.x - expected[0]) * 1920 < 0.01,
                  abs(point.y - expected[1]) * 1080 < 0.01 else { throw CheckError("Coordinate mismatch.") }
        }
        let future = BallObservation(time: cutoff.nextUp, x: 0.999, y: 0.001)
        guard try model.predict(at: cutoff, observations: past + [future]) == forecast,
              try model.predict(at: cutoff, observations: past, sceneStart: cutoff - 0.5).isEmpty,
              try model.predict(at: cutoff, observations: [past.last!]).isEmpty
        else { throw CheckError("A future mark, recent camera cut or empty prefix changed the contract.") }

        let rows: [BallObservation] = (0...14).map { i in
            let time = cutoff - 0.95 + Double(i) * 0.05
            let x: Double? = i == 12 ? nil : Double(i) / 15
            return BallObservation(time: time, x: x, y: i == 12 ? nil : 0.8)
        }
        let input = BallForecaster.inputRows(at: cutoff, observations: rows, sceneStart: 0)
        guard input?.count == 32, input?[0] == Float(7.0 / 15), input?[22] == 0 else {
            throw CheckError("Invisible annotations or truncation shifted the model inputs.")
        }
        print("Swift matched all seven forecast coordinates and passed the cutoff, visibility and camera-cut checks.")
    }
}

private struct CheckError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

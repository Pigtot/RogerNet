// Evaluate the production camera using only floor corners and specified locations to project.
import Foundation

@main enum MeasureCourtProjection {
    struct Scene: Decodable {
        let id: String
        let width, height: Double
        let court: CourtCorners
        let xyz: [[Double]]
        let lift: [Double]?
    }
    struct Measurements: Encodable {
        let id: String
        let pixels: [[Double]]
        let lifted: [Double]?
    }
    enum Failure: Error { case invalidCamera, invalidPoint }
    static func main() throws {
        let scenes = try JSONDecoder().decode([Scene].self, from: FileHandle.standardInput.readDataToEndOfFile())
        let result = try scenes.map { scene -> Measurements in
            let estimate: CourtProjection.HeightEstimate = CommandLine.arguments.contains("--flight-height") ? .flightFit : .courtGuide
            guard let p = CourtProjection(scene.court, aspect: scene.width / scene.height, heightEstimate: estimate)
            else { throw Failure.invalidCamera }
            func project(_ v: SIMD3<Double>) throws -> [Double] {
                guard let xy = p.image(v) else { throw Failure.invalidPoint }
                return [xy.x * scene.width, xy.y * scene.height]
            }
            let pixels = try scene.xyz.map { a in
                guard a.count == 3 else { throw Failure.invalidPoint }
                return try project(SIMD3(a[0], a[1], a[2]))
            }
            let lifted = try scene.lift.map { a -> [Double] in
                guard a.count == 3, let foot = p.court(SIMD2(a[0] / scene.width, a[1] / scene.height), height: 0)
                else { throw Failure.invalidPoint }
                return try project(SIMD3(foot.x, foot.y, a[2]))
            }
            return Measurements(id: scene.id, pixels: pixels, lifted: lifted)
        }
        try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(result))
    }
}

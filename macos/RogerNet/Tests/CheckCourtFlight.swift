// Verify camera projection and a single causal, smooth first-bounce curve.
import Foundation
import simd

@main enum CheckCourtFlight {
    static func main() throws {
        let corners = CourtCorners(corners: [
            .init(x: 0.32, y: 0.31), .init(x: 0.68, y: 0.31),
            .init(x: 0.16, y: 0.81), .init(x: 0.84, y: 0.81)
        ])
        guard let court = CourtProjection(corners, aspect: 16.0 / 9) else { fatalError("Invalid test court.") }
        for (corner, world) in zip(corners.corners, [
            SIMD3(-4.115, -11.885, 0), SIMD3(4.115, -11.885, 0),
            SIMD3(-4.115, 11.885, 0), SIMD3(4.115, 11.885, 0)
        ]) {
            guard let image = court.image(world), let back = court.court(image, height: 0) else { fatalError("Projection failed.") }
            precondition(simd_distance(image, SIMD2(corner.x, corner.y)) < 1e-8)
            precondition(simd_distance(back, SIMD2(world.x, world.y)) < 1e-7)
            precondition(court.insideSinglesOutline(image) == true)
        }
        precondition(court.insideSinglesOutline(SIMD2(0.5, 0.5)) == true)
        precondition(court.insideSinglesOutline(SIMD2(0.5, 0.21)) == false)
        precondition(court.insideSinglesOutline(SIMD2(1.15, 0.55)) == false)
        precondition(court.insideSinglesOutline(SIMD2(Double.nan, 0.5)) == nil)
        let rows = (0...12).map { index -> BallObservation in
            let t = Double(index - 12) / 60
            let image = court.image(SIMD3(0.4 + 2*t, 6 - 17*t, 1.4 + 3*t - 4.905*t*t))!
            return BallObservation(time: 1+t, x: image.x, y: image.y)
        }
        let target = court.image(SIMD3(1.4, -2.5, 1.4 + 1.5 - 4.905/4))!
        let predictions = [ForecastPoint(horizon: 0.5, x: target.x, y: target.y)]
        guard let flight = CourtFlight.fit(observations: rows, issued: predictions, cutoff: 1, projection: court),
              let landing = flight.landing, let bounce = court.court(SIMD2(landing.x, landing.y), height: 0),
              let atHalf = flight.location(at: 0.5) else { fatalError("No valid example flight.") }
        precondition(flight.samples.count == 33 && abs(bounce.x) < 4.115 && bounce.y < 0 && bounce.y >= -11.885)
        precondition(abs(flight.samples[0].x - rows.last!.x!) < 1e-8)
        precondition(hypot(atHalf.x - target.x, atHalf.y - target.y) < 0.03)
        for (a, b) in zip(flight.samples, flight.samples.dropFirst()) {
            precondition(hypot(a.x - b.x, a.y - b.y) < 0.035)
        }
        precondition(flight.location(at: 3) == nil)
        precondition(CourtFlight.fit(observations: rows, issued: predictions, cutoff: 1.5, projection: court) == nil)
        precondition(CourtProjection(CourtCorners(corners: corners.corners.reversed()), aspect: 16.0/9) == nil)
        print("Court corners round-trip, first flight starts at the latest observation and lands on the projected plane, interpolation stays continuous, and stale input is withheld.")
        if CommandLine.arguments.count == 3 {
            // Test the specific target that projected over the seating in the private footage audit.
            struct Registration: Decodable { let sha256: String }
            struct Trace: Decodable {
                struct Issue: Decodable { let tick: Int; let paths: [String: [[Double]]] }
                let movieSHA256: String
                let issued: [Issue]
            }
            let decoder = JSONDecoder()
            let registration = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
            let trace = try decoder.decode(Trace.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
            let hash = try decoder.decode(Registration.self, from: registration).sha256
            let layout = try decoder.decode(CourtCorners.self, from: registration)
            guard hash == trace.movieSHA256, let camera = CourtProjection(layout, aspect: 16.0/9),
                  let last = trace.issued.first(where: { $0.tick == 72 })?.paths["Transformer"]?.last,
                  last.count == 3, last[0] == 3,
                  camera.insideSinglesOutline(SIMD2(last[1]/1920, last[2]/1080)) == false else {
                throw NSError(domain: "CourtFlightReview", code: 1)
            }
            print("Brooksby at 6.00 s: the selected +3 s target falls outside the registered court outline in image space.")
        }
    }
}

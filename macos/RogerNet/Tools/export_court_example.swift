// Export the actual court projection and both issued flights for the local demo's bounce comparison.
import AppKit
import Foundation

@main @MainActor enum ExportCourtExample {
    struct Flight: Encodable {
        let cutoff, estimatedContact: Double
        let curve, remainingTimed, reboundTimed: [[Double]]
        let landingXY: [Double]
        let usesDrag: Bool
    }
    struct Example: Encodable { let movie: String; let courtLines: [[[Double]]]; let flights: [Flight] }

    static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw StudioError("Pass a local .app and output JSON.") }
        NSApplication.shared.setActivationPolicy(.prohibited)
        let resources = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        let studio = Studio(resources: resources, rememberWorkspace: false)
        studio.openShotDemo(firstBounce: true)
        try await wait { studio.ready && !studio.isSeeking && studio.finishedScans(at: studio.time) }
        guard let clip = studio.clip, let layout = clip.court,
              let camera = CourtProjection(layout, aspect: studio.size.width / studio.size.height) else {
            throw StudioError("The matched local movie needs its court alignment.")
        }
        let opening = studio.time
        func pixel(_ x: Double, _ y: Double) -> [Double] { [x * studio.size.width, y * studio.size.height] }
        let lines = [[-4.115,-11.885,4.115,-11.885],[-4.115,11.885,4.115,11.885],
                     [-4.115,-11.885,-4.115,11.885],[4.115,-11.885,4.115,11.885],
                     [-4.115,-6.4,4.115,-6.4],[-4.115,6.4,4.115,6.4],[0,-6.4,0,6.4]]
        let court = lines.compactMap { endpoints -> [[Double]]? in
            guard let a = camera.image(SIMD3(endpoints[0],endpoints[1],0)),
                  let b = camera.image(SIMD3(endpoints[2],endpoints[3],0)) else { return nil }
            return [pixel(a.x,a.y),pixel(b.x,b.y)]
        }
        var flights = [Flight]()
        for cutoff in [7.90, opening] {
            studio.seek(cutoff)
            try await wait { !studio.isSeeking && studio.finishedScans(at: cutoff) && abs(studio.time-cutoff) < 1e-5 && studio.issuedCutoff == studio.time }
            guard let flight = studio.flight(for: .transformer), let landing = flight.landing else {
                throw StudioError("No fitted first-bounce curve at the selected cutoff.")
            }
            func timed(_ values: [(lead: Double, point: CGPoint)]) -> [[Double]] {
                values.map { [$0.lead] + pixel($0.point.x, $0.point.y) }
            }
            let remaining = flight.remainingSamples()
            flights.append(Flight(cutoff:cutoff, estimatedContact:cutoff + flight.remaining,
                                  curve:remaining.map { pixel($0.point.x,$0.point.y) },
                                  remainingTimed: timed(remaining), reboundTimed: timed(flight.reboundSamples),
                                  landingXY: pixel(landing.x,landing.y), usesDrag: flight.usesDrag))
        }
        let report = Example(movie: clip.url.lastPathComponent, courtLines:court, flights:flights)
        let encoder=JSONEncoder(); encoder.outputFormatting = [.prettyPrinted,.sortedKeys]
        try encoder.encode(report).write(to: URL(fileURLWithPath:CommandLine.arguments[2]),options:.atomic)
    }

    private static func wait(_ condition: () -> Bool) async throws {
        let limit = ContinuousClock.now.advanced(by:.seconds(120))
        while !condition() {
            if ContinuousClock.now > limit { throw StudioError("Court example timed out.") }
            try await Task.sleep(for:.milliseconds(25))
        }
    }
}

// Check time-aware ribbon interpolation and gaps independently of a display or model.
import SwiftUI

@main
enum CheckForecastRibbons {
    static func main() {
        let fade = ForecastRibbon.previousOpacity
        precondition(fade(.nan) == 0 && fade(-1) == 0)
        precondition(fade(0) == 0.55 && fade(0.065) == 0 && fade(1) == 0)
        precondition(abs(fade(0.0325) - 0.275) < 1e-9)
        precondition((1...65).allSatisfy { fade(Double($0) / 1000) < fade(Double($0 - 1) / 1000) })
        func knot(_ time: Double, _ x: CGFloat, _ y: CGFloat) -> RibbonKnot {
            RibbonKnot(time: time, point: CGPoint(x: x, y: y))
        }
        let knots = [knot(0, 18, 50), knot(0.2, 52, 19), knot(0.5, 95, 41),
                     knot(1, 81, 41), knot(2, 81, 41), knot(3, 95, 42)]
        let samples = ForecastRibbon.samples(knots)
        for (a, b) in zip(samples, samples.dropFirst()) {
            precondition(a.time < b.time)
        }
        for knot in knots {
            precondition(samples.first(where: { $0.time == knot.time })?.point == knot.point)
        }
        for (a, b) in zip(knots, knots.dropFirst()) {
            for sample in samples where a.time < sample.time && sample.time < b.time {
                for axis in [\CGPoint.x, \CGPoint.y] {
                    let lo = min(a.point[keyPath: axis], b.point[keyPath: axis])
                    let hi = max(a.point[keyPath: axis], b.point[keyPath: axis])
                    precondition(sample.point[keyPath: axis] >= lo - 1e-9 && sample.point[keyPath: axis] <= hi + 1e-9)
                }
            }
        }
        let linear = ForecastRibbon.samples([knot(0, 0, 3), knot(2, 20, 7)])
        for point in linear {
            precondition(abs(point.point.x - 10 * point.time) < 1e-9)
            precondition(abs(point.point.y - (3 + 2 * point.time)) < 1e-9)
        }
        let schedule = knots.map(\.time)
        precondition(ForecastRibbon.runs([knots[0], knots[1], knots[3]], schedule: schedule).map(\.count) == [2, 1])
        precondition(ForecastRibbon.runs([knots[0], knot(0.2, .nan, 3), knots[2], knots[3]],
                                         schedule: schedule).map(\.count) == [1, 2])
        print("Ribbon samples retain every endpoint, stay within each segment’s coordinate bounds and split at missing horizons.")
    }
}

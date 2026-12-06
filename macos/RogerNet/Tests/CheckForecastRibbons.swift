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
        // The frozen review fits the same curve as the film. A dot after a missing lead
        // is visible once played but cannot be scored across the gap.
        let issued = [knot(0, 0, 0), knot(1, 0.5, 0.5), knot(3, 1, 1)]
        let marks = [knot(0, 1, 1), knot(0.5, 0.25, 0.27), knot(2, 1, 1), knot(3, 1, 1)]
        let review = BallTrailReview(knots: issued, marks: marks, through: 2.9,
                                     schedule: [0, 1, 2, 3], imageSize: CGSize(width: 200, height: 100))
        precondition(review.forecast.count == 2 && review.observed.count == 2)
        precondition(review.distances.count == 1 && abs(review.meanDistance! - 2) < 1e-9)
        let before = BallTrailReview(knots: issued, marks: marks, through: 0,
                                     schedule: [0, 1, 2, 3], imageSize: CGSize(width: 200, height: 100))
        precondition(before.observed.isEmpty && before.meanDistance == nil)
        print("Ribbon samples retain every endpoint, stay within each segment’s coordinate bounds and split at missing horizons.")
    }
}

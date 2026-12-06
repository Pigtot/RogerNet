// Replay the native last second of a three-second ribbon at the previous issue's target time.
// stdin rows are x1 y1 x2 y2 x3 y3 gap expectedX expectedY, all distances in video pixels.
import Foundation

@main enum CheckBallRevision {
    static func main() {
        var count = 0
        var worst = 0.0
        while let line = readLine() {
            let values = line.split(separator: " ").compactMap { Double($0) }
            precondition(values.count == 9 && (0...1).contains(values[6]))
            let knots = (0..<3).map { k in
                RibbonKnot(time: Double(k + 1), point: CGPoint(x: values[2*k], y: values[2*k+1]))
            }
            let target = 3 - values[6]
            let trail = ForecastRibbon.samples(knots)
            let index = trail.firstIndex { $0.time >= target }!
            let a = trail[index-1], b = trail[index]
            let t = (target-a.time)/(b.time-a.time)
            let x = a.point.x + t*(b.point.x-a.point.x)
            let y = a.point.y + t*(b.point.y-a.point.y)
            worst = max(worst, hypot(x-values[7], y-values[8]))
            count += 1
        }
        precondition(count > 0 && worst < 0.01)
        print("Compared \(count) revisions with native ribbon geometry. Maximum difference \(worst) px.")
    }
}

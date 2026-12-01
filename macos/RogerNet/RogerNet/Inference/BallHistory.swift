// Forecast from completed examples in the current movie when no trained match model is loaded.
import Foundation

enum BallHistory {
    private struct Mark {
        let time: Double
        let point: SIMD2<Double>
    }

    static func forecast(at time: Double, observations: [BallObservation], sceneStart: Double) -> [ForecastPoint] {
        // Use the same observed prefix and minimum visibility as the learned models.
        guard BallForecaster.inputRows(at: time, observations: observations, sceneStart: sceneStart) != nil
        else { return [] }
        let end = upperBound(observations, time)
        let start = upperBound(observations, max(time - 90, sceneStart).nextDown)
        let marks: [Mark] = observations[start..<end].compactMap { row in
            guard row.isVisible, let x = row.x, let y = row.y else { return nil }
            return Mark(time: row.time, point: SIMD2(x, y))
        }
        guard let latest = marks.last, time - latest.time <= 0.35, marks.count >= 2 else { return [] }
        let before = marks[marks.count - 2]
        guard latest.time > before.time else { return [] }
        let velocity = (latest.point - before.point) / (latest.time - before.time)
        return BallForecaster.forecastHorizons.map { horizon in
            let lead = horizon + time - latest.time
            var candidates: [(distance: Double, point: SIMD2<Double>)] = []
            var target = 1
            var previousTime = -Double.infinity
            // Every candidate's endpoint has already happened in this movie and camera shot.
            // At most five past examples vote. Space their starts to reduce repeated votes.
            if latest.time - before.time <= 0.4 {
                for i in 1..<marks.count {
                    let mark = marks[i]
                    let goal = mark.time + lead
                    // A training endpoint must actually have occurred by this prediction cutoff.
                    guard goal <= time else { break }
                    guard mark.time - previousTime >= 0.25 else { continue }
                    let dt = mark.time - marks[i - 1].time
                    guard dt > 0, dt <= 0.4 else { continue }
                    target = max(i + 1, target)
                    while target + 1 < marks.count &&
                            abs(marks[target + 1].time - goal) < abs(marks[target].time - goal) {
                        target += 1
                    }
                    guard target < marks.count, abs(marks[target].time - goal) <= 0.08 else { continue }
                    previousTime = mark.time
                    let v = (mark.point - marks[i - 1].point) / dt
                    let delta = mark.point - latest.point
                    let dv = (v - velocity) * 0.18
                    let d = delta.x * delta.x + delta.y * delta.y + dv.x * dv.x + dv.y * dv.y
                    candidates.append((d, marks[target].point))
                }
            }
            let closest = candidates.sorted { $0.distance < $1.distance }.prefix(5)
            var guess = latest.point
            if !closest.isEmpty {
                var result = SIMD2<Double>.zero
                var sum = 0.0
                for candidate in closest {
                    let weight = 1 / (0.0025 + candidate.distance)
                    result += weight * candidate.point
                    sum += weight
                }
                guess = result / sum
            }
            return ForecastPoint(horizon: horizon, x: guess.x, y: guess.y)
        }
    }

    private static func upperBound(_ rows: [BallObservation], _ time: Double) -> Int {
        var low = 0, high = rows.count
        while low < high {
            let mid = low + (high - low) / 2
            if rows[mid].time <= time { low = mid + 1 } else { high = mid }
        }
        return low
    }
}

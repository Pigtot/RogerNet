// Estimate near- and far-player foot positions up to three seconds beyond a video cutoff.
import Foundation

struct PlayerPrediction: Equatable, Sendable {
    let horizon: Double
    let x: Double
    let y: Double
}

struct PlayerTrails: Equatable, Sendable {
    let near: [PlayerPrediction]
    let far: [PlayerPrediction]
}

enum PlayerMotion {
    static let horizons: [Double] = [0.5, 1, 1.5, 2, 2.5, 3]

    struct Settings {
        var recoverySeconds: Double = 3.6
        var initialSpeedWeight: Double = 1
        var historySeconds: Double = 30
        var endRecoverySeconds: Double? = nil
        var endSpeedWeight: Double? = nil
    }

    // Frozen using the two original development clips, before scoring the other eight.
    // At 3 s the far player's last observed position won over motion and return-to-centre rules.
    private static let nearSettings = Settings(endSpeedWeight: 0.5)
    private static let farSettings = Settings(historySeconds: 8, endRecoverySeconds: .infinity,
                                              endSpeedWeight: 0)

    static func forecast(at time: Double, observations: [PlayerPair], sceneStart: Double,
                         settings: Settings? = nil) -> PlayerTrails {
        var upper = 0, high = observations.count
        while upper < high {
            let mid = upper + (high - upper) / 2
            if observations[mid].t <= time { upper = mid + 1 } else { high = mid }
        }
        var lower = upper
        let earliest = max(time - 0.7, sceneStart)
        while lower > 0 && observations[lower - 1].t >= earliest { lower -= 1 }
        let recent = observations[lower..<upper]
        var historyStart = lower
        let near = settings ?? nearSettings, far = settings ?? farSettings
        let start = max(time - max(near.historySeconds, far.historySeconds), sceneStart)
        while historyStart > 0 && observations[historyStart - 1].t >= start { historyStart -= 1 }
        let history = observations[historyStart..<lower]
        return PlayerTrails(near: trail(recent, history, time, \.near, near),
                            far: trail(recent, history, time, \.far, far))
    }

    private static func trail(_ rows: ArraySlice<PlayerPair>, _ history: ArraySlice<PlayerPair>,
                              _ time: Double, _ key: KeyPath<PlayerPair, PlayerPoint?>,
                              _ settings: Settings) -> [PlayerPrediction] {
        let sightings = rows.compactMap { row -> (t: Double, xy: SIMD2<Double>)? in
            guard let p = row[keyPath: key], p.x.isFinite, p.y.isFinite else { return nil }
            return (row.t, SIMD2(p.x, p.y))
        }
        guard let last = sightings.last, let first = sightings.first,
              time - last.t <= 0.4, last.t - first.t >= 0.12 else { return [] }
        // Fit image velocity from earlier foot observations. Dampen it as the player can
        // stop or change direction. A speed cap reduces the effect of a jumping detection.
        let n = Double(sightings.count)
        let meanT = sightings.reduce(0) { $0 + $1.t } / n
        let meanXY = sightings.reduce(SIMD2<Double>.zero) { $0 + $1.xy } / n
        var xx = 0.0, xy = SIMD2<Double>.zero
        for sighting in sightings {
            let t = sighting.t - meanT
            xx += t * t
            xy += t * (sighting.xy - meanXY)
        }
        var velocity = xy / max(xx, 0.0001)
        let speed = hypot(velocity.x, velocity.y)
        if speed > 0.55 { velocity *= 0.55 / speed }
        // Learn where this player has usually stood in this camera shot. Limit sampling
        // to 5 Hz so a burst of manual or automatic measurements gets no extra votes.
        var sum = SIMD2<Double>.zero, count = 0
        var previous = -Double.infinity
        for row in history where row.t >= time - settings.historySeconds && row.t - previous >= 0.19 {
            guard let p = row[keyPath: key], p.inFrame else { continue }
            sum += SIMD2(p.x, p.y)
            count += 1
            previous = row.t
        }
        let home = count >= 4 ? sum / Double(count) : last.xy
        return horizons.map { horizon in
            let dt = time - last.t + horizon
            let displacement = velocity * (0.5 * (1 - exp(-dt / 0.5)))
            func point(_ recovery: Double, _ weight: Double) -> SIMD2<Double> {
                let retain = exp(-dt / recovery)
                return retain * (last.xy + weight * displacement) + (1 - retain) * home
            }
            let short = point(settings.recoverySeconds, settings.initialSpeedWeight)
            let long = point(settings.endRecoverySeconds ?? settings.recoverySeconds,
                             settings.endSpeedWeight ?? settings.initialSpeedWeight)
            let blend = max(0, (horizon - 1) / 2)  // join the 1 s and 3 s choices continuously
            let position = (1 - blend) * short + blend * long
            return PlayerPrediction(horizon: horizon, x: position.x, y: position.y)
        }
    }
}

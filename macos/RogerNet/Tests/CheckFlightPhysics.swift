// Headless physics checks. Generate independent trajectories with fine midpoint steps,
// then compare the native first-flight estimate with known time and court contact.
import Foundation
import simd

@main enum CheckFlightPhysics {
    typealias V = SIMD3<Double>
    static let radius = 0.0335
    static let k = 1.21 * Double.pi * radius * radius * 0.55 / (2 * 0.057)

    struct Truth {
        var p, v: V
        let drag: Double

        func acceleration(_ speed: V) -> V {
            V(0, 0, -9.81) - drag * simd_length(speed) * speed
        }

        mutating func step(_ h: Double) {
            let mid = v + acceleration(v) * (h / 2)
            p += h * mid
            v += h * acceleration(mid)
        }

        func at(_ t: Double) -> V {
            let count = max(1, Int(ceil(abs(t) * 10000)))
            var copy = self
            for _ in 0..<count { copy.step(t / Double(count)) }
            return copy.p
        }

        func contact() -> Double {
            var copy = self
            for i in 1...17000 {
                copy.step(0.0001)
                if copy.p.z <= radius { return Double(i) / 10000 }
            }
            fatalError("Synthetic flight exceeded the test window")
        }
    }

    static let layout = CourtCorners(corners: [
        .init(x: 0.32, y: 0.31), .init(x: 0.68, y: 0.31),
        .init(x: 0.16, y: 0.81), .init(x: 0.84, y: 0.81)
    ])
    static let camera = CourtProjection(layout, aspect: 16.0 / 9)!

    struct TimingCase: Encodable { let marks:[BallObservation]; let x,y:Double; let layout:CourtCorners }
    static func synthetic(noise: Double, independent: Bool = false) {
        var timingCases = [TimingCase]()
        let camera = independent ? CourtProjection(CourtCorners(corners: [
            .init(x: 0.34, y: 0.28), .init(x: 0.69, y: 0.28),
            .init(x: 0.20, y: 0.79), .init(x: 0.83, y: 0.79)
        ]), aspect: 16.0/9)! : Self.camera
        var attempts = 0, usedDrag = 0, rebounds = 0
        var distances = [Double](), timing = [Double]()
        for side in [-1.0, 1.0] {
            for speed in (independent ? [14.5, 19.0, 21.5] : [12.0, 17.0, 22.0]) {
                for lift in (independent ? [0.8, 2.7, 3.65] : [0.0, 2.0, 4.0]) {
                    for height in (independent ? [1.28, 1.72] : [1.35, 1.85]) {
                        let truth = Truth(p: V(0.25, 6 * side, height), v: V(independent ? -2.2 : 1.6, -speed * side, lift), drag: k)
                        let impact = truth.contact(), end = truth.at(impact)
                        guard abs(end.y) < 17 else { continue }
                        // Exclude a net collision using independent fine-step simulation.
                        var sim = truth, blocked = false
                        for _ in 0..<Int(impact * 10000) {
                            let before = sim.p
                            sim.step(0.0001)
                            if before.y * sim.p.y <= 0 && sim.p.z < 0.914 + radius { blocked = true }
                        }
                        guard !blocked else { continue }
                        var rows = [BallObservation]()
                        for i in 0...12 {
                            let t = -0.3 + Double(i) * 0.025
                            let world = truth.at(t)
                            guard world.z > radius, let xy = camera.image(world) else { continue }
                            rows.append(.init(time: 1+t, x: xy.x + noise*sin(7.0*Double(i))/1920,
                                              y: xy.y + noise*cos(11.0*Double(i))/1080))
                        }
                        guard rows.count == 13, rows.allSatisfy({ $0.isVisible }) else { continue }
                        attempts += 1
                        // An ideal +0.2 s short head isolates flight reconstruction error.
                        // The estimated model receives only past centres and this single prior.
                        let q = camera.image(truth.at(0.2))!
                        let prior = [ForecastPoint(horizon: 0.2, x: q.x, y: q.y)]
                        guard let fit = CourtFlight.fit(observations: rows, issued: prior, cutoff: 1, projection: camera),
                              let point = fit.landing, let ground = camera.court(SIMD2(point.x, point.y), height: 0) else { continue }
                        distances.append(simd_length(ground - SIMD2(end.x,end.y)))
                        timing.append(abs(fit.duration-impact))
                        #if !ORIGINAL
                        if fit.usesDrag {
                            usedDrag += 1
                            if !independent && noise == 0 { timingCases.append(TimingCase(marks:rows,x:q.x,y:q.y,layout:layout)) }
                        }
                        let rebound = fit.reboundSamples
                        // A fitted landing immediately before the net can leave no supported rebound.
                        if !rebound.isEmpty {
                            rebounds += 1
                            precondition(rebound.count > 1 && rebound[0].lead == fit.remaining && rebound[0].point == fit.samples.last)
                            precondition(rebound.last!.lead <= fit.remaining + 0.18 + 1e-9)
                            precondition(rebound.allSatisfy { $0.point.x.isFinite && $0.point.y.isFinite })
                            precondition(zip(rebound,rebound.dropFirst()).allSatisfy { $0.lead < $1.lead })
                        }
                        let imageOnly = CourtFlight.fit(observations: rows, issued: prior, cutoff: 1, projection: nil)
                        if let imageOnly {
                            precondition(imageOnly.landing == nil && imageOnly.reboundSamples.isEmpty)
                            precondition(imageOnly.remainingSamples().last?.point == imageOnly.samples.last)
                        }
                        let later = rows + [.init(time: 1.01, x: 0.95, y: 0.01)]
                        precondition(fit == CourtFlight.fit(observations: later, issued: prior, cutoff: 1, projection: camera))
                        precondition(fit.location(at: fit.remaining + 0.00001) == nil)
                        precondition(fit.location(at: -.infinity) == nil && fit.location(at: .nan) == nil)
                        if fit.usesDrag && noise == 0 {
                            let t = 0.173421
                            let exact = camera.image(truth.at(t))!
                            let predicted = fit.location(at: t)!
                            precondition(hypot(exact.x - predicted.x, exact.y - predicted.y) < 0.001)
                        }
                        let contact = fit.location(at: fit.remaining)!
                        let center = camera.court(SIMD2(contact.x,contact.y),height:radius)!
                        precondition(simd_distance(center, ground) < 1e-6)
                        let aged = CourtFlight.fit(observations: rows, issued: prior, cutoff: 1.035, projection: camera)!
                        let remaining = aged.remainingSamples()
                        precondition(remaining.count == 33 && abs(remaining[0].lead) < 1e-12)
                        precondition(remaining[0].point == aged.location(at: 0))
                        precondition(remaining.last!.lead == aged.remaining && remaining.last!.point == aged.samples.last)
                        precondition(zip(remaining,remaining.dropFirst()).allSatisfy { $0.lead < $1.lead })
                        #endif
                    }
                }
            }
        }
        #if !ORIGINAL
        if let path = ProcessInfo.processInfo.environment["ROGERNET_TIMING_INPUTS"], !timingCases.isEmpty {
            try! JSONEncoder().encode(timingCases).write(to:URL(fileURLWithPath:path))
        }
        precondition(rebounds * 2 > attempts)
        if noise == 0 {
            precondition(usedDrag * 2 > attempts)
            precondition(distances.reduce(0,+) / Double(distances.count) < 2)
        }
        #endif
        precondition(attempts > 12 && distances.count == attempts)
        print(independent ? "independent" : "development", "noise amplitude px", noise, "valid", distances.count, "/", attempts, "drag", usedDrag,
              "mean ground miss m", distances.reduce(0,+)/Double(distances.count),
              "mean time miss s", timing.reduce(0,+)/Double(timing.count))
    }

    static func main() throws {
        #if !ORIGINAL
        for incoming in [V(0,0,-5), V(24,-4,-5), V(0.5,0.2,-11)] {
            let hit = FlightDynamics(position: V(0,0,radius), velocity: incoming, drag: k)
            let next = hit.rebound()!
            precondition(next.position == hit.position && next.velocity.z == -0.74 * incoming.z)
            precondition(simd_length_squared(next.velocity) < simd_length_squared(incoming))
            precondition(next.velocity.x * incoming.x >= 0 && next.velocity.y * incoming.y >= 0)
            precondition(next.advanced(0.001).position.z > radius && next.rebound() == nil)
            for i in 1...18 {
                let t = Double(i)/100
                let p = next.advanced(t).position
                precondition(p.z > radius)
                let independent = Truth(p: next.position, v: next.velocity, drag: k).at(t)
                precondition(simd_distance(p, independent) < 0.00001)
            }
            let loss = hypot(incoming.x-next.velocity.x, incoming.y-next.velocity.y)
            precondition(loss <= 0.55 * (next.velocity.z-incoming.z) + 1e-8)
            // Thin-shell rotational energy acquired under a tangential impulse.
            precondition(simd_length_squared(next.velocity) + 1.5*loss*loss < simd_length_squared(incoming))
            if incoming.x == 0 {
                precondition(next.velocity.x == 0 && next.velocity.y == 0)
                let peak = next.advanced(next.velocity.z / 9.81).position.z - radius
                precondition(peak > 0.60 && peak < 0.71)
            }
        }
        // The screen-only fallback cannot infer a floor contact or a rebound.
        let plain = [BallObservation(time: 0.8, x: 0.25, y: 0.3), BallObservation(time: 1, x: 0.4, y: 0.4)]
        let fallback = CourtFlight.fit(observations: plain, issued: [.init(horizon: 0.5, x: 0.65, y: 0.7)],
                                       cutoff: 1.07, projection: nil)!
        precondition(fallback.reboundSamples.isEmpty && fallback.landing == nil)
        precondition(abs(fallback.remaining - 0.5) < 1e-10 && fallback.location(at: 0.1) == nil)
        precondition(fallback.remainingSamples().first!.point != fallback.samples.first!)
        for drag in [0.0, k] {
            let truth = Truth(p: V(1,5,1.5), v: V(3,-24,3.7), drag: drag)
            let model = FlightDynamics(position: truth.p, velocity: truth.v, drag: drag)
            let t = model.impact(before: 1.65)!
            precondition(abs(t - truth.contact()) < 0.00011)
            precondition(abs(model.advanced(t).position.z - radius) < 1e-7)
            precondition(model.advanced(t).velocity.z < 0)
            for s in [-0.25,0.013,0.2,0.67,t] {
                precondition(simd_distance(model.advanced(s).position, truth.at(s)) < 0.00001)
            }
            precondition(model.impact(before: t-0.001) == nil)
        }
        #endif
        synthetic(noise: 0)
        synthetic(noise: 1)
        synthetic(noise: 0, independent: true)
        synthetic(noise: 1, independent: true)
        guard CommandLine.arguments.count == 3 else { return }
        let dir = URL(fileURLWithPath: CommandLine.arguments[1])
        let decoder = JSONDecoder()
        let layout = try decoder.decode(CourtCorners.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
        let court = CourtProjection(layout, aspect: 16.0/9)!
        for time in [7.9,8.3] {
            let rows = try decoder.decode([BallObservation].self, from: Data(contentsOf: dir.appendingPathComponent("obs-\(time).json")))
            let values = try decoder.decode([[Double]].self, from: Data(contentsOf: dir.appendingPathComponent("forecast-\(time).json")))
            let issued = values.map { ForecastPoint(horizon: $0[0], x: $0[1], y: $0[2]) }
            let fit = CourtFlight.fit(observations: rows, issued: issued, cutoff: time, projection: court)!
            let point = fit.landing!, x = point.x*1920, y = point.y*1080
            print("Murray",time,"xy",x,y,"time",time+fit.duration-fit.age,"miss",hypot(x-678,y-655))
            #if !ORIGINAL
            print("drag",fit.usesDrag)
            #endif
        }
    }
}

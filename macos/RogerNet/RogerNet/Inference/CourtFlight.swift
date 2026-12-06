// Fit a causal first flight in court metres and stop at the first estimated ground contact.
import CoreGraphics
import Foundation
import simd

struct CourtCorners: Codable, Equatable, Sendable {
    struct Corner: Codable, Equatable, Sendable {
        let x: Double
        let y: Double
    }
    // Far left, far right, near left, near right, all where singles sidelines meet a painted line.
    let corners: [Corner]
    var serviceLines = false
    var start: Double? = nil
    var end: Double? = nil
    var referenceTime: Double? = nil
    var sha256: String? = nil

    // A premeasured layout belongs to a specific camera view. A cut invalidates
    // it even when the file contains no suggested end to the shot.
    func available(at time: Double, sceneStart: Double, duration: Double) -> Bool {
        let reference = referenceTime ?? start ?? 0
        return reference.isFinite && reference >= 0 && reference < duration
            && time >= reference && sceneStart <= reference
            && time >= (start ?? 0) && time < (end ?? duration) && time < duration
    }
}

struct CourtProjection: Equatable {
    typealias Point = SIMD2<Double>
    typealias Vector = SIMD3<Double>
    private let lateral, depth, vertical, origin: Vector
    private let aspect: Double

    // The landing solver was validated with the original height estimate. The metric
    // estimate improves known heights, but destabilized some single-camera landings.
    enum HeightEstimate { case flightFit, courtGuide }

    init?(_ layout: CourtCorners, aspect: Double, heightEstimate: HeightEstimate = .flightFit) {
        guard layout.corners.count == 4, aspect.isFinite, aspect > 0 else { return nil }
        let points = layout.corners.map { Point($0.x, $0.y / aspect) }
        let polygon = [points[0], points[1], points[3], points[2]]
        guard zip(polygon, Array(polygon.dropFirst()) + [polygon[0]]).allSatisfy({ pair in
            let side = pair.1 - pair.0
            return polygon.allSatisfy { point in
                let delta = point - pair.0
                return side.x * delta.y - side.y * delta.x >= -1e-8
            }
        }), points[1].x - points[0].x >= 0.06, points[3].x - points[2].x >= 0.12,
           min(points[2].y, points[3].y) - max(points[0].y, points[1].y) >= 0.05 / aspect else { return nil }
        let baseline = layout.serviceLines ? 6.4 : 11.885
        let ground = [Point(-4.115, -baseline), Point(4.115, -baseline),
                      Point(-4.115, baseline), Point(4.115, baseline)]
        var rows = [[Double]]()
        for (uv, screen) in zip(ground, points) {
            rows.append([uv.x, uv.y, 1, 0, 0, 0, -uv.x * screen.x, -uv.y * screen.x, screen.x])
            rows.append([0, 0, 0, uv.x, uv.y, 1, -uv.x * screen.y, -uv.y * screen.y, screen.y])
        }
        guard let h = Self.solve(rows) else { return nil }
        lateral = Vector(h[0], h[3], h[6])
        depth = Vector(h[1], h[4], h[7])
        origin = Vector(h[2], h[5], 1)
        self.aspect = aspect
        let centre = Point(0.5, 0.5 / aspect)
        let horizontal = Point(h[0], h[3]) - centre * h[6]
        let downcourt = Point(h[1], h[4]) - centre * h[7]
        // In camera coordinates a metre along each painted axis has the same length,
        // and the two axes are perpendicular. Solve both constraints for f², assuming
        // square pixels and a centred principal point. On a head-on court the angle
        // alone carries no focal information, while the equal lengths still do.
        let coefficients = Point(2 * h[6] * h[7], h[6] * h[6] - h[7] * h[7])
        let targets = Point(-2 * simd_dot(horizontal, downcourt),
                            simd_length_squared(downcourt) - simd_length_squared(horizontal))
        let strength = simd_length_squared(coefficients)
        let f2: Double
        switch heightEstimate {
        case .courtGuide:
            f2 = strength > 1e-16 ? simd_dot(coefficients, targets) / strength : 1
        case .flightFit:
            let denominator = h[6] * h[7]
            f2 = abs(denominator) > 1e-8 ? -simd_dot(horizontal, downcourt) / denominator : 1
        }
        let focal = f2.isFinite && (0.20...9).contains(f2) ? sqrt(f2) : 1
        let u = Vector(horizontal.x / focal, horizontal.y / focal, h[6])
        let v = Vector(downcourt.x / focal, downcourt.y / focal, h[7])
        let normal = simd_cross(u, v)
        guard simd_length(normal) > 1e-8 else { return nil }
        let n = simd_normalize(normal) * ((simd_length(u) + simd_length(v)) / 2)
        let axis = Vector(n.x * focal + centre.x * n.z, n.y * focal + centre.y * n.z, n.z)
        vertical = axis.y - origin.y * axis.z < 0 ? axis : -axis
    }

    func image(_ point: Vector) -> Point? {
        let p = origin + lateral * point.x + depth * point.y + vertical * point.z
        guard p.z > 0.05 else { return nil }
        let result = Point(p.x / p.z, aspect * p.y / p.z)
        return result.x.isFinite && result.y.isFinite ? result : nil
    }

    func court(_ pixel: Point, height: Double) -> Point? {
        let p = Point(pixel.x, pixel.y / aspect)
        let base = origin + vertical * height
        let a = lateral.x - p.x * lateral.z, b = depth.x - p.x * depth.z
        let c = lateral.y - p.y * lateral.z, d = depth.y - p.y * depth.z
        let x = p.x * base.z - base.x, y = p.y * base.z - base.y
        let determinant = a * d - b * c
        guard abs(determinant) > 1e-10 else { return nil }
        return Point((d * x - b * y) / determinant, (a * y - c * x) / determinant)
    }

    // Only classify a point in the picture against painted lines. A lob can appear outside
    // this polygon even if the ball will land well inside the court.
    func insideSinglesOutline(_ pixel: Point) -> Bool? {
        let corners = [Vector(-4.115, -11.885, 0), Vector(4.115, -11.885, 0),
                       Vector(4.115, 11.885, 0), Vector(-4.115, 11.885, 0)].compactMap(image)
        guard corners.count == 4, pixel.x.isFinite, pixel.y.isFinite else { return nil }
        for i in corners.indices {
            let edge = corners[(i + 1) % 4] - corners[i], offset = pixel - corners[i]
            if edge.x * offset.y - edge.y * offset.x < -1e-8 { return false }
        }
        return true
    }

    private static func solve(_ equations: [[Double]]) -> [Double]? {
        var m = equations
        let n = m.count
        for column in 0..<n {
            guard let pivot = (column..<n).max(by: { abs(m[$0][column]) < abs(m[$1][column]) }),
                  abs(m[pivot][column]) > 1e-11 else { return nil }
            m.swapAt(column, pivot)
            let scale = m[column][column]
            for j in column...n { m[column][j] /= scale }
            for i in 0..<n where i != column {
                let factor = m[i][column]
                for j in column...n { m[i][j] -= factor * m[column][j] }
            }
        }
        return m.map { $0[n] }
    }
}

// Only the court geometry is shown while checking a paused frame. The vertical
// bracket uses a known object in the footage and is independent of ball detections.
struct CourtAlignmentGuide {
    let lines: [[CGPoint]]
    let base, top: CGPoint

    init?(_ layout: CourtCorners, aspect: Double) {
        guard let p = CourtProjection(layout, aspect: aspect, heightEstimate: .courtGuide) else { return nil }
        func image(_ x: Double, _ y: Double, _ z: Double = 0) -> CGPoint? {
            p.image(SIMD3(x, y, z)).map { CGPoint(x: $0.x, y: $0.y) }
        }
        let w = 4.115, s = 6.4
        let coordinates: [[(Double, Double)]] = [[(-w,-s), (w,-s)], [(-w,s), (w,s)],
                           [(-w,-s), (-w,s)], [(w,-s), (w,s)], [(0,-s), (0,s)]]
        let paths = coordinates.map { pair in pair.compactMap { image($0.0, $0.1) } }
        guard paths.allSatisfy({ $0.count == 2 }), let base = image(0,0), let top = image(0,0,0.914)
        else { return nil }
        self.lines = paths
        self.base = base
        self.top = top
    }
}

// SI units. The same nominal ball as the project simulator, in still air with no spin.
// Height is always the centre of the ball. Ground contact is z == radius, descending.
struct FlightDynamics: Equatable {
    typealias V = SIMD3<Double>
    static let radius = 0.0335
    static let gravity = 9.81
    static let standardDrag = 1.21 * Double.pi * radius * radius * 0.55 / (2 * 0.057)
    let position: V
    let velocity: V
    let drag: Double

    private func acceleration(_ v: V) -> V {
        V(0, 0, -Self.gravity) - drag * simd_length(v) * v
    }

    func advanced(_ seconds: Double) -> Self {
        if drag == 0 {
            let g = V(0, 0, -Self.gravity)
            return Self(position: position + (velocity + g * (0.5 * seconds)) * seconds,
                        velocity: velocity + g * seconds, drag: 0)
        }
        // Signed steps also project backwards through the observed prefix during fitting.
        let n = max(1, Int(ceil(abs(seconds) * 60)))
        let h = seconds / Double(n)
        var p = position, v = velocity
        for _ in 0..<n {
            let a = acceleration(v)
            let v2 = v + a * (h / 2), b = acceleration(v2)
            let v3 = v + b * (h / 2), c = acceleration(v3)
            let v4 = v + c * h, d = acceleration(v4)
            p += (v + 2 * v2 + 2 * v3 + v4) * (h / 6)
            v += (a + 2 * b + 2 * c + d) * (h / 6)
        }
        return Self(position: p, velocity: v, drag: drag)
    }

    func impact(before limit: Double) -> Double? {
        let clearance = position.z - Self.radius
        guard clearance > 0, limit > 0 else { return nil }
        if drag == 0 {
            let root = sqrt(velocity.z * velocity.z + 2 * Self.gravity * clearance)
            let t = velocity.z < 0 ? 2 * clearance / (root - velocity.z) : (root + velocity.z) / Self.gravity
            return t <= limit ? t : nil
        }
        guard advanced(limit).position.z <= Self.radius else { return nil }
        // Under gravity and drag the descending branch can cross this plane only once.
        var lo = 0.0, hi = limit
        for _ in 0..<32 {
            let mid = (lo + hi) / 2
            if advanced(mid).position.z > Self.radius { lo = mid } else { hi = mid }
        }
        return (lo + hi) / 2
    }

    func clearsNet(until end: Double) -> Bool {
        guard position.y * advanced(end).position.y < 0 else { return true }
        var lo = 0.0, hi = end
        for _ in 0..<22 {
            let mid = (lo + hi) / 2
            if position.y * advanced(mid).position.y > 0 { lo = mid } else { hi = mid }
        }
        let p = advanced((lo + hi) / 2).position
        // A conservative centre-height check. The exact local cord profile is unknown.
        return p.z >= 0.914 + Self.radius
    }

    // A conditional hard-court example. No incoming spin is measured. Bound the
    // friction impulse both by Coulomb sliding and by the point at which a hollow
    // shell starts rolling (I = 2 m r² / 3). Never reverse the horizontal velocity.
    func rebound() -> Self? {
        guard abs(position.z - Self.radius) < 1e-6, velocity.z < 0 else { return nil }
        let restitution = 0.74, friction = 0.55
        let speed = hypot(velocity.x, velocity.y)
        let loss = min(0.4 * speed, friction * (1 + restitution) * -velocity.z)
        let scale = speed > 0 ? 1 - loss / speed : 1
        let v = V(velocity.x * scale, velocity.y * scale, -restitution * velocity.z)
        return Self(position: V(position.x, position.y, Self.radius), velocity: v, drag: drag)
    }
}

struct CourtFlight: Equatable {
    let duration: Double
    let samples: [CGPoint]
    let landing: CGPoint?
    let age: Double

    private var motion: FlightDynamics? = nil
    private var camera: CourtProjection? = nil
    private var control: SIMD2<Double>? = nil
    var usesDrag: Bool { (motion?.drag ?? 0) > 0 }

    var remaining: Double { duration - age }

    // Keep the uncertain continuation separate from the first-flight estimate and
    // from every scored point. Stop short of another impact or a net crossing.
    var reboundSamples: [(lead: Double, point: CGPoint)] {
        guard let motion, let camera, let last = samples.last, landing != nil,
              let bounce = motion.advanced(duration).rebound() else { return [] }
        var path = [(lead: remaining, point: last)]
        for i in 1...18 {
            let t = Double(i) / 100
            let p = bounce.advanced(t).position
            guard p.z > FlightDynamics.radius, p.y * bounce.position.y >= 0,
                  let xy = camera.image(p) else { break }
            path.append((lead: remaining + t, point: CGPoint(x: xy.x, y: xy.y)))
        }
        return path.count >= 2 ? path : []
    }

    // The fit starts at the last measured frame. The display starts at the issue
    // time, which can be later when a detector skips a frame.
    func remainingSamples() -> [(lead: Double, point: CGPoint)] {
        guard remaining > 0, samples.count >= 2 else { return [] }
        return (0..<samples.count).compactMap { i in
            let lead = i == samples.count - 1 ? remaining : remaining * Double(i) / Double(samples.count - 1)
            return center(at: lead).map { (lead, $0) }
        }
    }

    func location(at lead: Double) -> CGPoint? {
        guard landing != nil else { return nil }
        return center(at: lead)
    }

    private func center(at lead: Double) -> CGPoint? {
        guard lead.isFinite, lead >= 0, lead <= remaining, duration > 0 else { return nil }
        if lead == remaining { return samples.last }
        let elapsed = min(duration, lead + age)
        if let motion, let camera, let xy = camera.image(motion.advanced(elapsed).position) {
            return CGPoint(x: xy.x, y: xy.y)
        }
        guard let control, let first = samples.first, let last = samples.last else { return nil }
        let u = elapsed / duration, v = 1 - u
        let xy = v*v*SIMD2(first.x, first.y) + 2*u*v*control + u*u*SIMD2(last.x, last.y)
        return CGPoint(x: xy.x, y: xy.y)
    }

    private struct Mark {
        let t: Double
        let xy: SIMD2<Double>
    }

    static func fit(observations: [BallObservation], issued: [ForecastPoint], cutoff: Double,
                    projection: CourtProjection?) -> Self? {
        guard cutoff.isFinite else { return nil }
        // An accidentally supplied future suffix cannot change a forecast.
        let observed = observations.prefix { $0.time <= cutoff }
        guard let latest = observed.last, latest.isVisible, cutoff - latest.time <= 0.18,
              let x = latest.x, let y = latest.y else { return nil }
        let available = observed.suffix(16).reversed().prefix { latest.time - $0.time <= 0.6 && $0.isVisible }
        let dense = available.prefix { latest.time - $0.time <= 0.32 }
        let recent = dense.count >= 3 ? dense : available
        let rows = recent.compactMap { row -> Mark? in
            guard let x = row.x, let y = row.y else { return nil }
            return Mark(t: row.time - latest.time, xy: SIMD2(x, y))
        }.reversed()
        let marks = Array(rows)
        guard let first = marks.first, marks.count >= 2, first.t < -0.04,
              zip(marks, marks.dropFirst()).allSatisfy({ $0.t < $1.t }) else { return nil }
        let anchor = SIMD2(x, y)
        let age = cutoff - latest.time
        let short = issued.first { $0.horizon == 0.5 && (0...1).contains($0.x) && (0...1).contains($0.y) }
            ?? issued.first { $0.horizon == 0.2 && (0...1).contains($0.x) && (0...1).contains($0.y) }
        let goal = short.map { Mark(t: $0.horizon + age, xy: SIMD2($0.x, $0.y)) }
        if let projection, let flight = calibrated(marks, anchor: anchor, target: goal, projection: projection, age: age) {
            return flight
        }
        return imageArc(marks, anchor: anchor, target: goal, age: age)
    }

    // A single camera cannot reliably distinguish height, speed and drag on every shot.
    // Admit the extra dynamics only if they predict withheld *past* marks better than
    // an equally refined gravity fit. Both start from the same observed ray.
    private static func supportedDrag(_ marks: [Mark], seed: FlightDynamics,
                                      camera: CourtProjection) -> FlightDynamics? {
        guard marks.count >= 7, let first = marks.first, first.t <= -0.18 else { return nil }
        let hold = max(2, marks.count / 4)
        // Withhold the oldest marks. The latest observed centre anchors all candidates.
        let fitting = Array(marks.dropFirst(hold)), check = Array(marks.prefix(hold))
        func error(_ state: FlightDynamics, _ rows: [Mark]) -> Double {
            var total = 0.0
            for row in rows {
                let p = state.advanced(row.t).position
                guard p.z >= FlightDynamics.radius, let xy = camera.image(p) else { return .infinity }
                total += simd_length_squared(xy - row.xy)
            }
            return total / Double(rows.count)
        }
        guard let vacuum = refine(fitting, seed: seed, camera: camera, drag: 0),
              let drag = refine(fitting, seed: seed, camera: camera, drag: FlightDynamics.standardDrag),
              error(drag, check) < 0.75 * error(vacuum, check),
              let fitted = refine(marks, seed: drag, camera: camera, drag: FlightDynamics.standardDrag),
              error(fitted, marks) < 0.000002,
              let time = fitted.impact(before: 1.65), time >= 0.16,
              let shorterTime = drag.impact(before: 1.65), abs(shorterTime - time) <= 0.04,
              fitted.clearsNet(until: time) else { return nil }
        let end = fitted.advanced(time).position
        // Reject ill-conditioned depth estimates. Removing a few older pixels must
        // not move the proposed landing far downcourt even when reprojection is good.
        guard abs(end.x) < 9.5, abs(end.y) < 18,
              simd_distance(end, drag.advanced(shorterTime).position) <= 0.5 else { return nil }
        return fitted
    }

    private static func refine(_ marks: [Mark], seed: FlightDynamics, camera: CourtProjection,
                               drag: Double) -> FlightDynamics? {
        // Four unknowns: current height and three velocity components. The viewing ray
        // fixes lateral position and depth at each trial height. Damped least squares
        // compares every proposal at the actual observed frame times.
        guard let anchor = marks.last?.xy else { return nil }
        typealias Params = SIMD4<Double>
        func state(_ q: Params) -> FlightDynamics? {
            guard (0.04...5).contains(q.x), abs(q.w) < 18,
                  (1.5...65).contains(hypot(q.y, q.z)),
                  let p = camera.court(anchor, height: q.x), abs(p.x) < 12, abs(p.y) < 20 else { return nil }
            return FlightDynamics(position: SIMD3(p.x, p.y, q.x), velocity: SIMD3(q.y, q.z, q.w), drag: drag)
        }
        func residual(_ q: Params) -> [Double]? {
            guard let flight = state(q) else { return nil }
            var result: [Double] = []
            result.reserveCapacity(marks.count * 2)
            for row in marks {
                guard let xy = camera.image(flight.advanced(row.t).position) else { return nil }
                result += [xy.x - row.xy.x, xy.y - row.xy.y]
            }
            return result
        }
        func loss(_ r: [Double]) -> Double { r.reduce(0) { $0 + $1 * $1 } }
        var q = Params(seed.position.z, seed.velocity.x, seed.velocity.y, seed.velocity.z)
        guard var r = residual(q) else { return nil }
        var damping = 1e-7
        for _ in 0..<12 {
            var j = Array(repeating: Params.zero, count: r.count)
            for k in 0..<4 {
                var next = q
                next[k] += 1e-5
                guard let other = residual(next) else { return nil }
                for i in r.indices { j[i][k] = (other[i] - r[i]) / 1e-5 }
            }
            var normal = matrix_identity_double4x4 * damping
            var rhs = Params.zero
            for i in r.indices {
                rhs -= j[i] * r[i]
                for k in 0..<4 { normal[k] += j[i] * j[i][k] }
            }
            let step = normal.inverse * rhs
            if simd_length(step) < 1e-7 { break }
            if let trial = residual(q + step), loss(trial) < loss(r) {
                q += step
                r = trial
                damping = max(1e-13, damping * 0.2)
            } else { damping *= 10 }
        }
        return state(q)
    }

    private static func calibrated(_ marks: [Mark], anchor: SIMD2<Double>, target: Mark?,
                                   projection p: CourtProjection, age: Double) -> Self? {
        var best: (score: Double, start: SIMD2<Double>, speed: SIMD2<Double>, height: Double, lift: Double, landing: Double)?
        let time2 = marks.reduce(0.0) { $0 + $1.t * $1.t }
        guard marks.count >= 3, time2 > 0.005 else { return nil }
        for height in [0.35, 0.65, 1.0, 1.4, 1.9, 2.5, 3.2, 4.0] {
            guard let start = p.court(anchor, height: height), abs(start.x) < 12, abs(start.y) < 20 else { continue }
            for lift in stride(from: -6.0, through: 8.0, by: 1.0) {
                let landing = (lift + sqrt(lift * lift + 19.62 * (height - FlightDynamics.radius))) / 9.81
                guard (0.16...1.65).contains(landing), landing > age else { continue }
                var speed = SIMD2<Double>.zero
                var prior: [SIMD2<Double>] = []
                for m in marks {
                    let z = height + lift * m.t - 4.905 * m.t * m.t
                    guard z >= -0.08, let ground = p.court(m.xy, height: z) else { break }
                    speed += (ground - start) * m.t
                    prior.append(ground)
                }
                guard prior.count == marks.count else { continue }
                speed /= time2
                let pace = simd_length(speed)
                guard (1.5...65).contains(pace) else { continue }
                let end = start + speed * landing
                // Permit genuine out balls. Reject flights landing in the stands or beyond
                // the modeled playing area, without snapping a point onto a painted line.
                guard abs(end.x) < 9.5, abs(end.y) < 18 else { continue }
                func image(_ t: Double) -> SIMD2<Double>? {
                    let ground = start + speed * t
                    return p.image(SIMD3(ground.x, ground.y, max(0, height + lift * t - 4.905 * t * t)))
                }
                let errors = marks.compactMap { mark in image(mark.t).map { simd_length_squared($0 - mark.xy) } }
                guard errors.count == marks.count else { continue }
                let residual = errors.reduce(0, +) / Double(errors.count)
                guard residual <= 0.00015 else { continue }
                var score = residual + 0.000035 * pow(height - 1.45, 2) + 0.000002 * lift * lift
                if let target, let expected = image(min(target.t, landing)) {
                    score += 0.055 * min(0.04, simd_length_squared(expected - target.xy))
                }
                if speed.y != 0 {
                    let atNet = -start.y / speed.y
                    if atNet > 0 && atNet < landing {
                        let atHeight = height + lift * atNet - 4.905 * atNet * atNet
                        if atHeight < 0.914 + FlightDynamics.radius { continue }
                    }
                }
                if score < best?.score ?? .infinity { best = (score, start, speed, height, lift, landing) }
            }
        }
        guard let best else { return nil }
        let seed = FlightDynamics(position: SIMD3(best.start.x, best.start.y, best.height),
                                  velocity: SIMD3(best.speed.x, best.speed.y, best.lift), drag: 0)
        let motion = supportedDrag(marks, seed: seed, camera: p) ?? seed
        guard let time = motion.impact(before: 1.65), time > age else { return nil }
        let impact = motion.advanced(time).position
        guard let floor = p.image(SIMD3(impact.x, impact.y, 0)) else { return nil }
        let samples = (0...32).compactMap { index -> CGPoint? in
            let t = time * Double(index) / 32
            guard let xy = p.image(motion.advanced(t).position) else { return nil }
            return CGPoint(x: xy.x, y: xy.y)
        }
        guard samples.count == 33 else { return nil }
        return Self(duration: time, samples: samples, landing: CGPoint(x: floor.x, y: floor.y),
                    age: age, motion: motion, camera: p)
    }

    private static func imageArc(_ marks: [Mark], anchor: SIMD2<Double>, target: Mark?, age: Double) -> Self? {
        // With no camera alignment, offer a single screen-space curve through the short
        // prediction. Its tip is a forecast point and never represents ground contact.
        guard let target, let first = marks.first else { return nil }
        let displacement = target.xy - anchor
        let length = simd_length(displacement)
        let incoming = anchor - first.xy
        guard length > 0.012, simd_length(incoming) > 0.008,
              simd_dot(incoming, displacement) >= -0.12 * length * simd_length(incoming) else { return nil }
        let tangent = simd_normalize(incoming)
        let control = anchor + tangent * min(0.48 * length, simd_length(incoming) * target.t / -first.t / 2)
        let samples = (0...28).map { index -> CGPoint in
            let t = Double(index) / 28, u = 1 - t
            let point = u * u * anchor + 2 * t * u * control + t * t * target.xy
            return CGPoint(x: point.x, y: point.y)
        }
        return Self(duration: target.t, samples: samples, landing: nil, age: age, control: control)
    }
}

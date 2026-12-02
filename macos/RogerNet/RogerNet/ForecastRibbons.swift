// Render time-aware forecast ribbons in image pixels without changing the model's endpoints.
import SwiftUI

struct RibbonKnot: Equatable {
    let time: Double
    let point: CGPoint
}

enum RibbonTip {
    case circle, square, triangle, diamond

    func path(at p: CGPoint, radius r: CGFloat) -> Path {
        let box = CGRect(x: p.x-r, y: p.y-r, width: 2*r, height: 2*r)
        switch self {
        case .circle: return Path(ellipseIn: box)
        case .square: return Path(box)
        case .triangle, .diamond:
            var path = Path()
            path.move(to: CGPoint(x: p.x, y: p.y-r))
            if self == .triangle {
                path.addLine(to: CGPoint(x: p.x+r, y: p.y+r))
                path.addLine(to: CGPoint(x: p.x-r, y: p.y+r))
            } else {
                path.addLine(to: CGPoint(x: p.x+r, y: p.y))
                path.addLine(to: CGPoint(x: p.x, y: p.y+r))
                path.addLine(to: CGPoint(x: p.x-r, y: p.y))
            }
            path.closeSubpath()
            return path
        }
    }

    func draw(at point: CGPoint, radius: CGFloat, color: Color, in ctx: GraphicsContext) {
        let marker = path(at: point, radius: radius)
        ctx.stroke(marker, with: .color(.black.opacity(0.78)), lineWidth: 4)
        ctx.stroke(marker, with: .color(color), lineWidth: 2)
    }
}

enum ForecastRibbon {
    // Ease a revision in display time, so slow-motion playback uses the same short transition.
    // The endpoint markers always stay at the current issued coordinates.
    static func previousOpacity(elapsed: Double) -> Double {
        guard elapsed.isFinite, elapsed >= 0, elapsed < 0.065 else { return 0 }
        let u = elapsed / 0.065
        return 0.55 * (1 - u * u * (3 - 2 * u))
    }

    // A missing horizon cuts the ribbon. Endpoints beyond the image are still meaningful:
    // clip the final drawing to the video instead of dragging those endpoints onto its edge.
    static func runs(_ knots: [RibbonKnot], schedule: [Double]) -> [[RibbonKnot]] {
        var result: [[RibbonKnot]] = []
        var previous: Int?
        for knot in knots {
            guard knot.point.x.isFinite, knot.point.y.isFinite,
                  let slot = schedule.firstIndex(of: knot.time) else { previous = nil; continue }
            if let previous, slot == previous + 1 {
                result[result.count-1].append(knot)
            } else {
                result.append([knot])
            }
            previous = slot
        }
        return result
    }

    // PCHIP: a time-weighted harmonic mean preserves monotonicity. At a reversal the
    // tangent is zero so interpolating a turn cannot add an extra peak in either axis.
    private static func slopes(_ knots: [RibbonKnot], _ axis: KeyPath<CGPoint, CGFloat>) -> [CGFloat] {
        let spans = zip(knots, knots.dropFirst()).map { CGFloat($1.time - $0.time) }
        let rates = spans.indices.map { i in
            (knots[i+1].point[keyPath: axis] - knots[i].point[keyPath: axis]) / spans[i]
        }
        var derivatives = [rates[0]]
        for i in 1..<rates.count {
            let a = rates[i-1], b = rates[i]
            guard a*b > 0 else { derivatives.append(0); continue }
            let w1 = 2*spans[i] + spans[i-1], w2 = spans[i] + 2*spans[i-1]
            derivatives.append((w1+w2) / (w1/a + w2/b))
        }
        derivatives.append(rates[rates.count-1])
        return derivatives
    }

    static func samples(_ knots: [RibbonKnot]) -> [RibbonKnot] {
        guard knots.count > 1 else { return knots }
        let dx = slopes(knots, \.x), dy = slopes(knots, \.y)
        var result = [knots[0]]
        for i in 0..<(knots.count-1) {
            let a = knots[i], b = knots[i+1], dt = b.time - a.time
            let distance = hypot(b.point.x-a.point.x, b.point.y-a.point.y)
            let count = Int(min(48, max(4, ceil(distance / 5))))
            for step in 1..<count {
                let u = CGFloat(step) / CGFloat(count), v = 1-u
                func coordinate(_ p: CGFloat, _ q: CGFloat, _ m: CGFloat, _ n: CGFloat) -> CGFloat {
                    return (1+2*u)*v*v*p + u*u*(3-2*u)*q + dt*u*v*(v*m-u*n)
                }
                let point = CGPoint(x: coordinate(a.point.x, b.point.x, dx[i], dx[i+1]),
                                    y: coordinate(a.point.y, b.point.y, dy[i], dy[i+1]))
                result.append(RibbonKnot(time: a.time + Double(u)*dt, point: point))
            }
            result.append(b) // Include the exact issued coordinate at every horizon.
        }
        return result
    }

    static func draw(_ knots: [RibbonKnot], radius: CGFloat, color: Color, in ctx: GraphicsContext) {
        guard let start = knots.first, let end = knots.last, end.time > start.time else { return }
        let trail = samples(knots)
        var fill = Path(), centre = Path()
        centre.move(to: start.point)
        func width(at time: Double) -> CGFloat {
            radius * (1 - 0.65 * (time-start.time) / (end.time-start.time))
        }
        // Add the tapered segments in one fill pass so translucent overlaps stay even.
        for (a, b) in zip(trail, trail.dropFirst()) {
            let x = b.point.x-a.point.x, y = b.point.y-a.point.y, length = hypot(x, y)
            guard length > 0.001 else { continue }
            let nx = -y/length, ny = x/length, ra = width(at: a.time), rb = width(at: b.time)
            fill.move(to: CGPoint(x: a.point.x - nx*ra, y: a.point.y - ny*ra))
            fill.addLine(to: CGPoint(x: b.point.x - nx*rb, y: b.point.y - ny*rb))
            fill.addLine(to: CGPoint(x: b.point.x + nx*rb, y: b.point.y + ny*rb))
            fill.addLine(to: CGPoint(x: a.point.x + nx*ra, y: a.point.y + ny*ra))
            fill.closeSubpath()
            fill.addEllipse(in: CGRect(x: a.point.x-ra, y: a.point.y-ra, width: 2*ra, height: 2*ra))
            centre.addLine(to: b.point)
        }
        ctx.fill(fill, with: .color(color.opacity(0.43)))
        ctx.stroke(centre, with: .color(.black.opacity(0.44)),
                   style: StrokeStyle(lineWidth: 2.4, lineCap: .round, lineJoin: .round))
        ctx.stroke(centre, with: .color(color.opacity(0.95)),
                   style: StrokeStyle(lineWidth: 1.15, lineCap: .round, lineJoin: .round))
    }
}

struct TrailSwatch: View {
    let color: Color
    let tip: RibbonTip?

    var body: some View {
        Canvas { ctx, size in
            let a = CGPoint(x: 4, y: size.height/2), b = CGPoint(x: size.width-5, y: size.height/2)
            if let tip {
                ForecastRibbon.draw([RibbonKnot(time: 0, point: a), RibbonKnot(time: 1, point: b)],
                                    radius: 3.3, color: color, in: ctx)
                tip.draw(at: b, radius: 3, color: color, in: ctx)
            } else {
                var line = Path()
                line.move(to: a)
                line.addLine(to: b)
                ctx.stroke(line, with: .color(.primary), lineWidth: 1.25)
                for point in [a, b] {
                    let circle = RibbonTip.circle.path(at: point, radius: 2.4)
                    ctx.fill(circle, with: .color(color))
                    ctx.stroke(circle, with: .color(.black.opacity(0.7)), lineWidth: 0.9)
                }
            }
        }.frame(width: 30, height: 12).accessibilityHidden(true)
    }
}

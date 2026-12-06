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

    static func samples(_ knots: [RibbonKnot]) -> [RibbonKnot] { samples(knots, maxTimeStep: nil) }

    static func samples(_ knots: [RibbonKnot], maxTimeStep: Double?) -> [RibbonKnot] {
        guard knots.count > 1 else { return knots }
        let dx = slopes(knots, \.x), dy = slopes(knots, \.y)
        var result = [knots[0]]
        for i in 0..<(knots.count-1) {
            let a = knots[i], b = knots[i+1], dt = b.time - a.time
            let distance = hypot(b.point.x-a.point.x, b.point.y-a.point.y)
            let temporal = maxTimeStep.map { ceil(dt / $0) } ?? 0
            let count = Int(min(48, max(4, temporal, ceil(distance / 5))))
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

    // The review cursor and the score read the same sampled path. A gap, an off-clock
    // time or an isolated endpoint never produces a made-up connecting segment.
    static func position(at t: Double, in runs: [[RibbonKnot]]) -> CGPoint? {
        guard t.isFinite else { return nil }
        for run in runs {
            guard let a = run.first, let b = run.last, a.time <= t, t <= b.time else { continue }
            var lo = 0, hi = run.count - 1
            while lo < hi {
                let mid = lo + (hi - lo) / 2
                if run[mid].time < t { lo = mid + 1 } else { hi = mid }
            }
            let right = run[lo]
            if right.time == t || lo == 0 { return right.point }
            let left = run[lo - 1], u = (t - left.time) / (right.time - left.time)
            return CGPoint(x: left.point.x + u * (right.point.x - left.point.x),
                           y: left.point.y + u * (right.point.y - left.point.y))
        }
        return nil
    }

    // Nathaniel Smith and Stéfan van der Walt's CC0 Viridis, all 256 sRGB entries
    // rounded to eight bits from Matplotlib's official colormap.
    private static let viridis: [UInt32] = [
        0x440154, 0x440256, 0x450457, 0x450559, 0x46075A, 0x46085C, 0x460A5D, 0x460B5E,
        0x470D60, 0x470E61, 0x471063, 0x471164, 0x471365, 0x481467, 0x481668, 0x481769,
        0x48186A, 0x481A6C, 0x481B6D, 0x481C6E, 0x481D6F, 0x481F70, 0x482071, 0x482173,
        0x482374, 0x482475, 0x482576, 0x482677, 0x482878, 0x482979, 0x472A7A, 0x472C7A,
        0x472D7B, 0x472E7C, 0x472F7D, 0x46307E, 0x46327E, 0x46337F, 0x463480, 0x453581,
        0x453781, 0x453882, 0x443983, 0x443A83, 0x443B84, 0x433D84, 0x433E85, 0x423F85,
        0x424086, 0x424186, 0x414287, 0x414487, 0x404588, 0x404688, 0x3F4788, 0x3F4889,
        0x3E4989, 0x3E4A89, 0x3E4C8A, 0x3D4D8A, 0x3D4E8A, 0x3C4F8A, 0x3C508B, 0x3B518B,
        0x3B528B, 0x3A538B, 0x3A548C, 0x39558C, 0x39568C, 0x38588C, 0x38598C, 0x375A8C,
        0x375B8D, 0x365C8D, 0x365D8D, 0x355E8D, 0x355F8D, 0x34608D, 0x34618D, 0x33628D,
        0x33638D, 0x32648E, 0x32658E, 0x31668E, 0x31678E, 0x31688E, 0x30698E, 0x306A8E,
        0x2F6B8E, 0x2F6C8E, 0x2E6D8E, 0x2E6E8E, 0x2E6F8E, 0x2D708E, 0x2D718E, 0x2C718E,
        0x2C728E, 0x2C738E, 0x2B748E, 0x2B758E, 0x2A768E, 0x2A778E, 0x2A788E, 0x29798E,
        0x297A8E, 0x297B8E, 0x287C8E, 0x287D8E, 0x277E8E, 0x277F8E, 0x27808E, 0x26818E,
        0x26828E, 0x26828E, 0x25838E, 0x25848E, 0x25858E, 0x24868E, 0x24878E, 0x23888E,
        0x23898E, 0x238A8D, 0x228B8D, 0x228C8D, 0x228D8D, 0x218E8D, 0x218F8D, 0x21908D,
        0x21918C, 0x20928C, 0x20928C, 0x20938C, 0x1F948C, 0x1F958B, 0x1F968B, 0x1F978B,
        0x1F988B, 0x1F998A, 0x1F9A8A, 0x1E9B8A, 0x1E9C89, 0x1E9D89, 0x1F9E89, 0x1F9F88,
        0x1FA088, 0x1FA188, 0x1FA187, 0x1FA287, 0x20A386, 0x20A486, 0x21A585, 0x21A685,
        0x22A785, 0x22A884, 0x23A983, 0x24AA83, 0x25AB82, 0x25AC82, 0x26AD81, 0x27AD81,
        0x28AE80, 0x29AF7F, 0x2AB07F, 0x2CB17E, 0x2DB27D, 0x2EB37C, 0x2FB47C, 0x31B57B,
        0x32B67A, 0x34B679, 0x35B779, 0x37B878, 0x38B977, 0x3ABA76, 0x3BBB75, 0x3DBC74,
        0x3FBC73, 0x40BD72, 0x42BE71, 0x44BF70, 0x46C06F, 0x48C16E, 0x4AC16D, 0x4CC26C,
        0x4EC36B, 0x50C46A, 0x52C569, 0x54C568, 0x56C667, 0x58C765, 0x5AC864, 0x5CC863,
        0x5EC962, 0x60CA60, 0x63CB5F, 0x65CB5E, 0x67CC5C, 0x69CD5B, 0x6CCD5A, 0x6ECE58,
        0x70CF57, 0x73D056, 0x75D054, 0x77D153, 0x7AD151, 0x7CD250, 0x7FD34E, 0x81D34D,
        0x84D44B, 0x86D549, 0x89D548, 0x8BD646, 0x8ED645, 0x90D743, 0x93D741, 0x95D840,
        0x98D83E, 0x9BD93C, 0x9DD93B, 0xA0DA39, 0xA2DA37, 0xA5DB36, 0xA8DB34, 0xAADC32,
        0xADDC30, 0xB0DD2F, 0xB2DD2D, 0xB5DE2B, 0xB8DE29, 0xBADE28, 0xBDDF26, 0xC0DF25,
        0xC2DF23, 0xC5E021, 0xC8E020, 0xCAE11F, 0xCDE11D, 0xD0E11C, 0xD2E21B, 0xD5E21A,
        0xD8E219, 0xDAE319, 0xDDE318, 0xDFE318, 0xE2E418, 0xE5E419, 0xE7E419, 0xEAE51A,
        0xECE51B, 0xEFE51C, 0xF1E51D, 0xF4E61E, 0xF6E620, 0xF8E621, 0xFBE723, 0xFDE725
    ]
    static func timeInk(_ progress: CGFloat) -> CGColor {
        let index = min(255,max(0,Int((progress*255).rounded())))
        let packed = viridis[index]
        return CGColor(srgbRed: CGFloat((packed >> 16) & 255)/255, green: CGFloat((packed >> 8) & 255)/255,
                       blue: CGFloat(packed & 255)/255, alpha: 1)
    }
    enum Role { case selectedBall, comparison, player }
    struct Style {
        let horizon: Double
        var opaque = false
        var patterned = false
        var tip: RibbonTip = .circle
        var compact = false
        var role: Role = .selectedBall
        var swatch = false

        var width: CGFloat {
            switch role {
            case .selectedBall: return swatch ? 4.6 : (compact ? 5.5 : 16)
            case .comparison: return swatch ? 3.1 : (compact ? 3.5 : (tip == .triangle ? 7.2 : 5.6))
            case .player: return swatch ? 2.6 : (compact ? 3 : 4.5)
            }
        }
        var opacity: CGFloat { opaque ? 1 : (role == .selectedBall ? 0.57 : (role == .player ? 0.69 : 0.47)) }
        func markColor(_ u: CGFloat, methodColor: Color) -> Color {
            role == .selectedBall ? Color(cgColor: ForecastRibbon.timeInk(u)) : methodColor
        }

        func progress(_ time: Double) -> CGFloat {
            CGFloat(min(1, max(0, time / max(0.001, horizon))))
        }

        var dashes: [CGFloat] {
            guard patterned || role == .comparison else { return [] }
            switch tip {
            case .square: return [8, 3]
            case .triangle: return [6, 3, 1.5, 3]
            case .diamond: return [3, 3]
            case .circle: return [1.5, 3]
            }
        }
    }

    struct Slice {
        var knots: [RibbonKnot]
        let distanceBefore: CGFloat
    }

    // Split the SAME sampled centreline at equal forecast times. A returning or looping ball
    // keeps its temporal colour order. Splitting cannot bridge gaps or move an issued position.
    static func slices(_ trail: [RibbonKnot], horizon: Double, bands: Int = 20) -> [Slice] {
        guard let first = trail.first, trail.count > 1, horizon > 0, bands > 0 else { return [] }
        let step = horizon / Double(bands)
        var boundary = (floor(first.time / step + 1e-9) + 1) * step
        var segment = [first], slices: [Slice] = [], distance: CGFloat = 0, start: CGFloat = 0
        func append(_ p: RibbonKnot) {
            if let previous = segment.last { distance += hypot(p.point.x-previous.point.x, p.point.y-previous.point.y) }
            segment.append(p)
        }
        for (a, b) in zip(trail, trail.dropFirst()) {
            guard b.time > a.time else { return [] }
            while boundary <= b.time + 1e-10 {
                let u = CGFloat(max(0, min(1, (boundary-a.time)/(b.time-a.time))))
                let knot = abs(boundary-b.time) <= 1e-10 ? b : RibbonKnot(time: boundary, point: CGPoint(
                    x: a.point.x + u*(b.point.x-a.point.x), y: a.point.y + u*(b.point.y-a.point.y)))
                append(knot)
                slices.append(Slice(knots: segment, distanceBefore: start))
                segment = [knot]
                start = distance
                boundary += step
            }
            if segment.last?.time != b.time { append(b) }
        }
        if segment.count > 1 { slices.append(Slice(knots: segment, distanceBefore: start)) }
        return slices
    }

    static func paint(_ knots: [RibbonKnot], smoothed: Bool, ink: NSColor, style: Style, in cg: CGContext) {
        guard knots.count > 1, let rgb = ink.usingColorSpace(.sRGB) else { return }
        let trail = smoothed ? samples(knots) : knots
        func path(_ list: [RibbonKnot]) -> CGPath {
            let path = CGMutablePath()
            path.move(to: list[0].point)
            for p in list.dropFirst() { path.addLine(to: p.point) }
            return path
        }
        let full = path(trail)
        let dash = style.dashes
        let centre = dash.isEmpty ? full : full.copy(dashingWithPhase: 0, lengths: dash)
        let silhouette = centre.copy(strokingWithWidth: style.width, lineCap: dash.isEmpty ? .round : .butt,
                                     lineJoin: .round, miterLimit: 2)
        cg.saveGState()
        defer { cg.restoreGState() }
        // Apply transparency ONCE after painting. Two overlapping parts of the same return
        // stay translucent over the footage, even when the ball doubles back across the line.
        if style.role != .selectedBall {
            // A single fill gives a uniform, quieter path without allocating a colour layer.
            cg.setFillColor(rgb.withAlphaComponent(style.opacity).cgColor)
            cg.addPath(silhouette)
            cg.fillPath()
            return
        }
        cg.clip(to: silhouette.boundingBoxOfPath.insetBy(dx:-1,dy:-1))
        cg.setAlpha(style.opacity)
        cg.beginTransparencyLayer(auxiliaryInfo: nil)
        cg.addPath(silhouette)
        cg.clip()
        cg.setFillColor(timeInk(style.progress(trail[0].time)))
        cg.fill(silhouette.boundingBoxOfPath)
        cg.setLineCap(.round)
        cg.setLineJoin(.round)
        cg.setLineWidth(style.width + 0.5)
        let bands = style.swatch ? 32 : 96
        for part in slices(trail, horizon: style.horizon, bands: bands) {
            guard let a = part.knots.first, let b = part.knots.last else { continue }
            let u = style.progress((a.time+b.time)/2)
            cg.setStrokeColor(timeInk(u))
            cg.addPath(path(part.knots))
            cg.strokePath()
        }
        cg.endTransparencyLayer()
    }

    static func draw(_ knots: [RibbonKnot], smoothed: Bool = false, color: Color, style: Style,
                     in ctx: GraphicsContext) {
        ctx.withCGContext { paint(knots, smoothed: smoothed, ink: NSColor(color), style: style, in: $0) }
    }

}

struct TrailSwatch: View {
    let color: Color
    let tip: RibbonTip?
    var role: ForecastRibbon.Role = .selectedBall
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityDifferentiateWithoutColor) private var differentiate

    var body: some View {
        Canvas { ctx, size in
            let a = CGPoint(x: 4, y: size.height/2), b = CGPoint(x: size.width-5, y: size.height/2)
            if let tip {
                ForecastRibbon.draw([RibbonKnot(time: 0, point: a), RibbonKnot(time: 3, point: b)],
                                    color: color, style: .init(horizon: 3, opaque: reduceTransparency,
                                                               patterned: differentiate, tip: tip, compact: true, role: role, swatch: true), in: ctx)
                tip.draw(at: b, radius: 3, color: role == .selectedBall ? Color(cgColor: ForecastRibbon.timeInk(1)) : color, in: ctx)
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

// Compare a frozen path at the times of measured dots. Distances use original movie pixels.
// A missing forecast time separates runs. The reviewer never joins two separate runs.
struct BallTrailReview {
    let forecast: [[RibbonKnot]]
    let observed: [RibbonKnot]
    let distances: [CGFloat]
    let size: CGSize

    init(knots: [RibbonKnot], marks: [RibbonKnot], through elapsed: Double,
         schedule: [Double], imageSize: CGSize) {
        size = imageSize
        func pixels(_ k: RibbonKnot) -> RibbonKnot {
            RibbonKnot(time: k.time, point: CGPoint(x: k.point.x * imageSize.width,
                                                   y: k.point.y * imageSize.height))
        }
        let runs = ForecastRibbon.runs(knots.map(pixels), schedule: schedule).map(ForecastRibbon.samples)
        forecast = runs
        let cutoff = min(elapsed, knots.last?.time ?? 0)
        let seen = marks.filter { $0.time > 0 && $0.time <= cutoff && $0.point.x.isFinite && $0.point.y.isFinite }.map(pixels)
        observed = seen
        distances = seen.compactMap { mark in
            guard let p = ForecastRibbon.position(at: mark.time, in: runs) else { return nil }
            return hypot(mark.point.x - p.x, mark.point.y - p.y)
        }
    }

    var meanDistance: CGFloat? { distances.isEmpty ? nil : distances.reduce(0,+) / CGFloat(distances.count) }
}

// Draw a ball's already observed motion without turning interpolated positions into detections.
import CoreGraphics

struct BallDisplayTrail {
    enum Source {
        case reviewed, detector(frameInterval: Double)

        var maximumGap: Double {
            switch self {
            case .reviewed: return 0.4
            // The detector can omit missed frames altogether. A two-frame gap therefore
            // breaks the trail even if it is shorter than a tenth of a second.
            case .detector(let frame): return frame.isFinite && frame > 0 ? min(0.10, 1.5 * frame) : 0
            }
        }
    }

    let marks: [RibbonKnot]          // Only original, visible source positions.
    let strokes: [[RibbonKnot]]      // Only the line may include interpolated positions.

    init(_ rows: ArraySlice<BallObservation>, through cutoff: Double, source: Source) {
        var marks: [RibbonKnot] = [], strokes: [[RibbonKnot]] = [], run: [RibbonKnot] = []
        func finish() {
            if run.count >= 2 { strokes.append(ObservedArcInterpolation.samples(run)) }
            run.removeAll(keepingCapacity: true)
        }
        if cutoff.isFinite {
            // Studio has already sliced at the latest camera cut and detector restart.
            // Discard the suffix before computing any slopes. A future mark cannot bend this line.
            for row in rows {
                guard row.time.isFinite else { finish(); continue }
                guard row.time <= cutoff else { break }
                guard row.isVisible, let x = row.x, let y = row.y else { finish(); continue }
                if let previous = run.last {
                    let interval = row.time - previous.time
                    if interval <= 0 || interval > source.maximumGap + 1e-9 { finish() }
                }
                let knot = RibbonKnot(time: row.time, point: CGPoint(x: x, y: y))
                marks.append(knot)
                run.append(knot)
            }
        }
        finish()
        self.marks = marks
        self.strokes = strokes
    }

    // Both painters use the same normalized points. SwiftUI's origin is at the
    // top left and the AppKit video layer's origin is at the bottom left.
    static func pixel(_ point: CGPoint, in rect: CGRect, bottomLeft: Bool) -> CGPoint {
        CGPoint(x:rect.minX + point.x * rect.width,
                y:bottomLeft ? rect.maxY - point.y * rect.height : rect.minY + point.y * rect.height)
    }

    func path(in rect: CGRect, bottomLeft: Bool) -> CGPath {
        let path = CGMutablePath()
        for stroke in strokes {
            guard let first = stroke.first else { continue }
            path.move(to: Self.pixel(first.point, in: rect, bottomLeft: bottomLeft))
            for knot in stroke.dropFirst() { path.addLine(to: Self.pixel(knot.point, in: rect, bottomLeft: bottomLeft)) }
        }
        return path
    }
}

// Keep impact as a boundary between two sets of physical samples. The contact
// oval uses the court point beneath the ball. The two centre lines meet above it.
struct BallDisplayFlight {
    let incoming, outgoing: [RibbonKnot]
    let ground: CGPoint?
    static let reboundWidth: CGFloat = 2.2
    static let dashes: [CGFloat] = [4, 3]

    init(_ flight: CourtFlight, showRebound: Bool) {
        incoming = flight.remainingSamples().map { RibbonKnot(time: $0.lead, point: $0.point) }
        ground = incoming.count > 1 ? flight.landing : nil
        let continuation = showRebound && ground != nil ? flight.reboundSamples : []
        outgoing = continuation.map { RibbonKnot(time: $0.lead, point: $0.point) }
    }

    func reboundPath(in rect: CGRect) -> CGPath {
        let path = CGMutablePath()
        if let first = outgoing.first {
            path.move(to: BallDisplayTrail.pixel(first.point, in: rect, bottomLeft: false))
            for p in outgoing.dropFirst() { path.addLine(to: BallDisplayTrail.pixel(p.point, in: rect, bottomLeft: false)) }
        }
        return path
    }
}

// A local camera-view enlargement around the estimated impact. The same display
// points per source pixel are used on both axes, including the centre-to-floor gap.
struct BallBounceDetail {
    static let panelHeight: CGFloat = 202
    let incoming, outgoing: [RibbonKnot]
    let ground: CGPoint
    let contactLead, secondsBefore, secondsAfter: Double
    let pointsPerSourcePixel: CGFloat

    init?(_ flight: CourtFlight, showRebound: Bool, sourceSize: CGSize, viewSize: CGSize) {
        guard let landing = flight.landing, flight.remaining > 0,
              sourceSize.width > 0, sourceSize.height > 0, viewSize.width > 28, viewSize.height > 28 else { return nil }
        let firstLead = max(0, flight.remaining - 0.12)
        guard let start = flight.location(at: firstLead) else { return nil }
        let full = flight.remainingSamples()
        var before = [RibbonKnot(time: firstLead, point: start)]
        before += full.filter { $0.lead > firstLead + 1e-12 }.map { RibbonKnot(time: $0.lead, point: $0.point) }
        guard before.count >= 2 else { return nil }
        let after = flight.reboundSamples.map { RibbonKnot(time: $0.lead, point: $0.point) }
        // Retain the frame of reference when the user toggles the rebound.
        let all = (before + after).map(\.point) + [landing]
        let xs = all.map { $0.x * sourceSize.width }, ys = all.map { $0.y * sourceSize.height }
        guard xs.allSatisfy(\.isFinite), ys.allSatisfy(\.isFinite) else { return nil }
        let xmin = xs.min()!, xmax = xs.max()!, ymin = ys.min()!, ymax = ys.max()!
        let scale = min((viewSize.width-28) / max(2,xmax-xmin), (viewSize.height-28) / max(2,ymax-ymin))
        func fit(_ p: CGPoint) -> CGPoint {
            CGPoint(x: viewSize.width/2 + (p.x*sourceSize.width - (xmin+xmax)/2)*scale,
                    y: viewSize.height/2 + (p.y*sourceSize.height - (ymin+ymax)/2)*scale)
        }
        func scaled(_ knot: RibbonKnot) -> RibbonKnot { RibbonKnot(time:knot.time, point:fit(knot.point)) }
        incoming = before.map(scaled)
        outgoing = showRebound ? after.map(scaled) : []
        ground = fit(landing)
        contactLead = flight.remaining
        secondsBefore = flight.remaining-firstLead
        secondsAfter = showRebound ? (after.last?.time ?? flight.remaining)-flight.remaining : 0
        pointsPerSourcePixel = scale
    }
}

// Reconstruct the observed ball between its original timestamped measurements.
enum ObservedArcInterpolation {
  static func samples(_ knots: [RibbonKnot], step: Double = 1.0 / 120) -> [RibbonKnot] {
    guard knots.count > 1 else { return knots }
    var groups = [[RibbonKnot]]()
    var current = [knots[0]]
    // A measured down-to-up turn keeps separate approach and departure tangents.
    // This drawing rule alone cannot identify a ground contact.
    for i in 1..<knots.count - 1 {
      let p = knots[i - 1].point
      let q = knots[i].point
      let r = knots[i + 1].point
      current.append(knots[i])
      if q.y - p.y > max(0.003, 0.25 * abs(q.x - p.x)),
        q.y - r.y > max(0.003, 0.25 * abs(q.x - r.x))
      {
        groups.append(current)
        current = [knots[i]]
      }
    }
    current.append(knots.last!)
    groups.append(current)
    var out = [RibbonKnot]()
    for group in groups {
      let h = zip(group, group.dropFirst()).map { $1.time - $0.time }
      let n = h.count
      func rates(_ key: KeyPath<CGPoint, CGFloat>) -> [CGFloat] {
        let d = (0..<n).map {
          (group[$0 + 1].point[keyPath: key] - group[$0].point[keyPath: key]) / h[$0]
        }
        guard n > 1 else { return [d[0], d[0]] }
        // One-sided PCHIP slope from the two adjacent secants. Limit it so the
        // curve stays within the measured interval on both axes.
        func edge(_ i: Int, _ j: Int) -> Double {
          let m = ((2 * h[i] + h[j]) * d[i] - h[i] * d[j]) / (h[i] + h[j])
          if m * d[i] <= 0 { return 0 }
          return d[i] * d[j] <= 0 && abs(m) > 3 * abs(d[i]) ? 3 * d[i] : m
        }
        var s = [edge(0, 1)]
        for i in 1..<n {
          let a = d[i - 1]
          let b = d[i]
          let w1 = 2 * h[i] + h[i - 1]
          let w2 = h[i] + 2 * h[i - 1]
          s.append(a * b <= 0 ? 0 : (w1 + w2) / (w1 / a + w2 / b))
        }
        return (s + [edge(n - 1, n - 2)]).map { CGFloat($0) }
      }
      let x = rates(\.x)
      let y = rates(\.y)
      if out.isEmpty { out.append(group[0]) }
      for i in 0..<n {
        let a = group[i]
        let b = group[i + 1]
        let dt = h[i]
        let count = min(48, max(4, Int(ceil(dt / step))))
        for j in 1..<count {
          let u = Double(j) / Double(count)
          let v = 1 - u
          func point(_ a: Double, _ b: Double, _ m: Double, _ n: Double) -> Double {
            (1 + 2 * u) * v * v * a + u * u * (3 - 2 * u) * b + dt * u * v * (v * m - u * n)
          }
          out.append(
            .init(
              time: a.time + u * dt,
              point: .init(
                x: point(a.point.x, b.point.x, x[i], x[i + 1]),
                y: point(a.point.y, b.point.y, y[i], y[i + 1]))))
        }
        out.append(b)
      }
    }
    return out
  }
}

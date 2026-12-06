// Draw observed marks and issued forecasts in the movie's displayed coordinate system.
import AVFoundation
import SwiftUI
import QuartzCore

extension BallMethod {
    var trailColor: Color {
        switch self {
        case .transformer: return Color(red: 1, green: 0.76, blue: 0.24)
        case .history: return Color(red: 0.56, green: 0.72, blue: 1)
        case .gru: return Color(red: 0.38, green: 1, blue: 0.68)
        case .pinn: return Color(red: 0.88, green: 0.69, blue: 1)
        }
    }

    var trailTip: RibbonTip {
        switch self {
        case .transformer: return .square
        case .gru: return .triangle
        case .pinn: return .diamond
        case .history: return .circle
        }
    }
}

enum PlayerTrailColor {
    static let near = Color(red: 0.28, green: 0.89, blue: 1)
    static let far = Color(red: 1, green: 0.61, blue: 0.42)
}

let trackedBallColor = Color.white

private extension Studio {
    var playsMoviePoses: Bool {
        isPlaying && !isSeeking && showPlayerPoses && !isCheckingPose && !aligningCourt && frozen == nil
    }
    var playsMovieBall: Bool {
        isPlaying && !isSeeking && !isCheckingPose && showObservations && usesRawBall && trackingEnabled
    }
}

// This isolated paused-frame view is also drawn by the headless visual check.
struct CourtGuideOverlay: View {
    let guide: CourtAlignmentGuide

    var body: some View {
        Canvas { ctx, size in
            func pixel(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * size.width, y: p.y * size.height) }
            var lines = Path()
            for segment in guide.lines {
                lines.move(to: pixel(segment[0]))
                lines.addLine(to: pixel(segment[1]))
            }
            for (ink, width) in [(Color.black, 3.0), (.white, 1.25)] {
                ctx.stroke(lines, with: .color(ink), style: StrokeStyle(lineWidth: width, dash: [6, 5]))
            }
            let base = pixel(guide.base), top = pixel(guide.top)
            var bracket = Path()
            bracket.move(to: base)
            bracket.addLine(to: top)
            for end in [top, base] {
                bracket.move(to: CGPoint(x: end.x - 6, y: end.y))
                bracket.addLine(to: CGPoint(x: end.x + 6, y: end.y))
            }
            ctx.stroke(bracket, with: .color(.black), lineWidth: 4)
            ctx.stroke(bracket, with: .color(.yellow), lineWidth: 2)
            guard CGRect(origin: .zero, size: size).contains(top) else { return }
            let label = ctx.resolve(Text("Net center · 0.914 m").font(.caption.weight(.medium)).foregroundStyle(.white))
            let measured = label.measure(in: size)
            let box = CGRect(x: min(max(2, top.x+9), max(2, size.width-measured.width-10)),
                             y: min(max(2, top.y-measured.height-6), max(2, size.height-measured.height-6)),
                             width: measured.width+8, height: measured.height+4)
            ctx.fill(Path(roundedRect: box, cornerRadius: 4), with: .color(.black))
            ctx.draw(label, at: CGPoint(x: box.midX, y: box.midY))
        }.allowsHitTesting(false)
    }
}

private struct Trails: View {
    @ObservedObject var studio: Studio
    let size: CGSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityDifferentiateWithoutColor) private var differentiate

    var body: some View {
        let animating = studio.isPlaying && !reduceMotion && studio.frozen == nil
        TimelineView(.animation(minimumInterval: 1.0 / 60, paused: !animating)) { _ in
            Canvas { context, _ in
                guard !studio.isSeeking else { return }
                var ctx = context
                let bounds = CGRect(origin: .zero, size: size)
                ctx.clip(to: Path(bounds))
                func coord(_ x: Double, _ y: Double) -> CGPoint {
                    CGPoint(x: x * size.width, y: y * size.height)
                }
                func observedDot(_ point: CGPoint, _ color: Color, radius: CGFloat) {
                    let circle = RibbonTip.circle.path(at: point, radius: radius)
                    ctx.stroke(circle, with: .color(.black.opacity(0.8)), lineWidth: 2)
                    ctx.fill(circle, with: .color(color))
                }
                var labels: [CGRect] = []
                func caption(_ title: String, nextTo anchor: CGPoint, below: Bool = false, showOffscreen: Bool = false) {
                    guard anchor.x.isFinite, anchor.y.isFinite, size.width > 30, size.height > 18 else { return }
                    let offscreen = !bounds.contains(anchor)
                    guard !offscreen || showOffscreen else { return }
                    let text = ctx.resolve(Text(title + (offscreen ? " · offscreen" : ""))
                        .font(.system(size: 11, weight: .medium)).foregroundStyle(.white))
                    let measure = text.measure(in: CGSize(width: min(160, size.width-10), height: 25))
                    let width = min(size.width-4, measure.width+8), height = measure.height+4
                    let x = min(max(2, below ? anchor.x-width/2 : anchor.x+5), size.width-width-2)
                    let y = min(max(2, below ? anchor.y+8 : anchor.y-height), size.height-height-2)
                    let candidates = [0, 1, -1, 2, -2, 3, -3].map { step in
                        CGRect(x:x, y:min(max(2,y+CGFloat(step)*(height+2)),size.height-height-2), width:width, height:height)
                    }
                    let box = candidates.first { l in !labels.contains { $0.intersects(l.insetBy(dx:-1,dy:-1)) } } ?? candidates[0]
                    labels.append(box)
                    ctx.fill(Path(roundedRect: box, cornerRadius: 4), with: .color(.black.opacity(reduceTransparency ? 1 : 0.83)))
                    ctx.draw(text, at: CGPoint(x:box.midX, y:box.midY))
                }
                func style(_ horizon: Double, _ tip: RibbonTip, _ role: ForecastRibbon.Role) -> ForecastRibbon.Style {
                    ForecastRibbon.Style(horizon: horizon, opaque: reduceTransparency, patterned: differentiate || role == .comparison, tip: tip, role: role)
                }
                // During playback the native movie surface draws raw marks at the decoded frame PTS.
                if studio.showObservations && studio.showsMovieBall && !(studio.isPlaying && studio.usesRawBall && studio.trackingEnabled) {
                    let color = trackedBallColor
                    let raw = studio.usesRawBall && studio.trackingEnabled
                    let position = animating ? studio.player.currentTime().seconds : studio.time
                    let marks = studio.displayedObservationTrail(at: position)
                    let geometry = BallDisplayTrail(marks, through: position,
                                                    source: raw ? .detector(frameInterval: studio.frameDuration) : .reviewed)
                    let path = Path(geometry.path(in: bounds, bottomLeft: false))
                    ctx.stroke(path, with: .color(.black.opacity(0.65)), lineWidth: 3)
                    ctx.stroke(path, with: .color(color.opacity(0.85)), lineWidth: 1.4)
                    if raw {
                        if let latest = marks.last, latest.isVisible, position - latest.time < studio.frameDuration,
                           let mark = geometry.marks.last {
                            let tip = coord(mark.point.x, mark.point.y)
                            RibbonTip.circle.draw(at: tip, radius: 4.2, color: color, in: ctx)
                        }
                    } else {
                        for mark in geometry.marks { observedDot(coord(mark.point.x, mark.point.y), color, radius: 2.4) }
                    }
                }

                let now = ContinuousClock.now
                let inspectingLaterFrame = studio.isLaterBallFrame
                // Crossfade whole curves on the display clock. Markers stay at the issued coordinates.
                func ribbon(_ current: [RibbonKnot], previous: [RibbonKnot], schedule: [Double],
                            color: Color, ink: ForecastRibbon.Style, issued: ContinuousClock.Instant) {
                    let elapsed = issued.duration(to: now) / .seconds(1)
                    let fade = animating ? ForecastRibbon.previousOpacity(elapsed: elapsed) : 0
                    var fresh = ctx
                    if fade > 0, previous != current, previous.map(\.time) == current.map(\.time) {
                        var old = ctx
                        old.opacity = fade
                        for run in ForecastRibbon.runs(previous, schedule: schedule) {
                            ForecastRibbon.draw(run, smoothed: true, color: color, style: ink, in: old)
                        }
                        fresh.opacity = 1 - fade
                    }
                    for run in ForecastRibbon.runs(current, schedule: schedule) {
                        ForecastRibbon.draw(run, smoothed: true, color: color, style: ink, in: fresh)
                    }
                }

                if studio.showsMovieFigures && !studio.aligningCourt && !studio.playsMoviePoses {
                    let position = studio.isPlaying ? studio.player.currentTime().seconds : studio.time
                    let future = (studio.figureMode == .predicted && studio.allowsShotForecast(at: position)) || studio.isCheckingPose
                    let frame = future ? studio.predictedPose(at: position) : studio.playerPoseFrame(at: position)
                    if let frame {
                        let target = studio.isCheckingPose ? studio.checkedVideoPose : nil
                        for (side, pose, measured, color) in [("Near", frame.nearPose, target?.nearPose, PlayerTrailColor.near),
                                                   ("Far", frame.farPose, target?.farPose, PlayerTrailColor.far)] {
                            if let pose {
                                PoseDrawing.draw(pose, predicted: future, color: color, in: ctx) { coord($0.x, $0.y) }
                                if let measured, let miss = PoseDrawing.jointMisses(pose, measured, size: studio.size)
                                        .max(by: { $0.distance < $1.distance }) {
                                    PoseDrawing.drawMiss(miss, in: ctx) { coord($0.x, $0.y) }
                                }
                                if future, let head = pose.joints[.nose] ?? pose.joints[.neck] {
                                    let when = studio.isCheckingPose ? "forecast" : "+\(StudioClock.lead(studio.poseLead)) s"
                                    caption("\(side) \(when)", nextTo: coord(head.x, head.y))
                                }
                            }
                        }
                    }
                }

                guard studio.showsMovieBall else { return }
                if studio.showPlayers && !inspectingLaterFrame && !studio.isCheckingPose {
                    let current = studio.drawnPlayers
                    let position = studio.isPlaying ? studio.player.currentTime().seconds : studio.time
                    let visiblePlayers = studio.frozen == nil || inspectingLaterFrame ? studio.livePlayers(at: position) : current
                    // When the corresponding three-second body is labelled beside its head, a second
                    // identical caption over its feet obscures the footage.
                    let labelledBodies = studio.showPlayerPoses && studio.figureMode == .predicted && studio.poseLead == 3
                        ? studio.predictedPose(at: position) : nil
                    let playerIssuedAt = studio.playerRevisionTime
                    func player(_ path: [PlayerPrediction], _ previous: [PlayerPrediction], color: Color,
                                tip: RibbonTip, side: String) {
                        guard let first = path.first, let end = path.last, end.horizon > 0 else { return }
                        func knots(_ values: [PlayerPrediction]) -> [RibbonKnot] {
                            values.map { RibbonKnot(time: $0.horizon, point: coord($0.x,$0.y)) }
                        }
                        ribbon(knots(path), previous: knots(previous), schedule: [0] + PlayerMotion.horizons,
                               color: color, ink: style(3, tip, .player), issued: playerIssuedAt)
                        let start = coord(first.x, first.y)
                        tip.draw(at: coord(end.x, end.y), radius: 5, color: color, in: ctx)
                        let body = side == "Near" ? labelledBodies?.nearPose : labelledBodies?.farPose
                        let head = body?.joints[.nose] ?? body?.joints[.neck]
                        let at = coord(end.x, end.y)
                        if head == nil || end.horizon != 3 || !bounds.contains(at) {
                            caption("\(side) +\(StudioClock.lead(end.horizon)) s", nextTo: at,
                                    below: true, showOffscreen: true)
                        }
                        guard first.horizon == 0, bounds.contains(start) else { return }
                        observedDot(start, color, radius: 3)
                    }
                    player(visiblePlayers.near, studio.lastPlayerPaths.near, color: PlayerTrailColor.near, tip: .circle, side: "Near")
                    player(visiblePlayers.far, studio.lastPlayerPaths.far, color: PlayerTrailColor.far, tip: .diamond, side: "Far")
                }

                let methods = studio.comparingModels ? studio.availableMethods.filter { $0 != studio.method } + [studio.method] : [studio.method]
                var ends: [(BallMethod, CGPoint)] = []
                var origins: [CGPoint] = []
                for method in methods {
                    let role: ForecastRibbon.Role = method == studio.method ? .selectedBall : .comparison
                    let ink = style(studio.lead, method.trailTip, role)
                    let path = studio.movieBallPath(for: method)
                    guard let end = path.last, end.horizon > 0 else { continue }
                    if studio.showsTimedBallTrail {
                        let knots = path.map { RibbonKnot(time: $0.horizon, point: coord($0.x, $0.y)) }
                        let runs = ForecastRibbon.runs(knots, schedule: [0] + BallForecaster.forecastHorizons)
                        let previous = (studio.previousBallPaths[method] ?? []).map {
                            RibbonKnot(time: $0.horizon, point: coord($0.x, $0.y))
                        }
                        ribbon(knots, previous: previous, schedule: [0] + BallForecaster.forecastHorizons,
                               color: method.trailColor, ink: ink, issued: studio.ballRevisionTime)
                        for run in runs {
                            // Each dot marks an issued model position on the time-coloured curve.
                            for knot in run where knot.time > 0 && knot.time < end.horizon {
                                observedDot(knot.point, ink.markColor(ink.progress(knot.time), methodColor: method.trailColor), radius: 2)
                            }
                        }
                        if method == studio.method, let cursor = studio.heldCursor {
                            let p = coord(cursor.point.x, cursor.point.y), t = cursor.elapsed
                            if let match = studio.heldBallFrame {
                                let observed = coord(match.measured.x, match.measured.y)
                                var link = Path()
                                link.move(to: p); link.addLine(to: observed)
                                let dash = StrokeStyle(lineWidth: 1.4, dash: [3,4])
                                ctx.stroke(link, with: .color(.black.opacity(0.8)), style: StrokeStyle(lineWidth: 3, dash: [3,4]))
                                ctx.stroke(link, with: .color(.white), style: dash)
                                var cross = Path()
                                // The centre stays open so the real ball is still visible underneath.
                                for (dx,dy) in [(1,0),(-1,0),(0,1),(0,-1)] {
                                    cross.move(to: CGPoint(x: observed.x+CGFloat(4*dx), y: observed.y+CGFloat(4*dy)))
                                    cross.addLine(to: CGPoint(x: observed.x+CGFloat(9*dx), y: observed.y+CGFloat(9*dy)))
                                }
                                ctx.stroke(cross, with: .color(.black), lineWidth: 3.5)
                                ctx.stroke(cross, with: .color(.white), lineWidth: 1.6)
                                caption(match.source.rawValue, nextTo: observed, below: true)
                            }
                            let ring = RibbonTip.circle.path(at: p, radius: 8)
                            ctx.stroke(ring, with: .color(.black), lineWidth: 4)
                            ctx.stroke(ring, with: .color(.white), lineWidth: 2)
                            caption(String(format: "Held +%.2f s", t), nextTo: p, showOffscreen: true)
                        }
                        if let first = knots.first, first.time == 0, bounds.contains(first.point),
                           !origins.contains(where: { hypot($0.x-first.point.x, $0.y-first.point.y) < 8 }) {
                            origins.append(first.point)
                            observedDot(first.point, trackedBallColor, radius: 2.7)
                            caption("+0 s", nextTo: first.point, below: true)
                        }
                        let name = studio.comparingModels ? method.rawValue : (inspectingLaterFrame ? "Held ball" : "Ball")
                        caption("\(name) +\(StudioClock.lead(end.horizon)) s", nextTo: coord(end.x, end.y), showOffscreen: true)
                    } else if let flight = studio.flight(for: method), flight.remaining > 0 {
                        // Display starts when the forecast was issued. A delayed detection can
                        // precede that instant. The ball centre ends one ball radius above ground.
                        let curves = BallDisplayFlight(flight, showRebound: studio.showRebound)
                        let flightKnots = curves.incoming.map { sample in
                            RibbonKnot(time: sample.time, point: coord(sample.point.x, sample.point.y))
                        }
                        guard flightKnots.count >= 2 else { continue }
                        ForecastRibbon.draw(flightKnots, color: method.trailColor,
                                            style: style(flight.remaining, method.trailTip, role), in: ctx)
                        if let last = curves.outgoing.last {
                            let path = Path(curves.reboundPath(in: bounds))
                            let outline = StrokeStyle(lineWidth: BallDisplayFlight.reboundWidth + 2, lineCap: .round, lineJoin: .round,
                                                      dash: BallDisplayFlight.dashes)
                            ctx.stroke(path, with: .color(.black.opacity(reduceTransparency ? 1 : 0.8)), style: outline)
                            let stroke = StrokeStyle(lineWidth: BallDisplayFlight.reboundWidth, lineCap: .round, lineJoin: .round,
                                                     dash: BallDisplayFlight.dashes)
                            ctx.stroke(path, with: .color(ink.markColor(1, methodColor: method.trailColor)), style: stroke)
                            if !studio.comparingModels { caption("Possible rebound", nextTo: coord(last.point.x, last.point.y)) }
                        }
                        if let bounce = curves.ground {
                            let at = coord(bounce.x, bounce.y)
                            let ring = Path(ellipseIn: CGRect(x: at.x - 8, y: at.y - 3.5, width: 16, height: 7))
                            ctx.stroke(ring, with: .color(.black.opacity(0.8)), lineWidth: 3.5)
                            ctx.stroke(ring, with: .color(ink.markColor(1, methodColor: method.trailColor)), lineWidth: 1.6)
                            if !studio.comparingModels, bounds.insetBy(dx: 12, dy: 12).contains(at) {
                                caption(String(format: "Est. bounce +%.1f s", flight.remaining), nextTo: at, below: true)
                            }
                        }
                    }
                    if studio.showsTimedBallTrail {
                        ends.append((method, coord(end.x, end.y)))
                    }
                }
                // Draw all terminal markers above the full set of ribbons in comparison mode.
                for (method, end) in ends {
                    let endInk = method == studio.method ? Color(cgColor: ForecastRibbon.timeInk(1)) : method.trailColor
                    method.trailTip.draw(at: end, radius: 6, color: endInk, in: ctx)
                }
                // Show the comparison on the scored video frame only. Keep the ball itself visible.
                if let held = studio.frozen, let mark = studio.targetMark,
                   abs(studio.time - mark.time) < studio.frameDuration, let x = mark.x, let y = mark.y {
                    let actual = coord(x, y)
                    var gap = Path()
                    gap.move(to: coord(held.point.x, held.point.y))
                    gap.addLine(to: actual)
                    ctx.stroke(gap, with: .color(.black.opacity(0.7)), lineWidth: 2.5)
                    ctx.stroke(gap, with: .color(.white), lineWidth: 1)
                    RibbonTip.circle.draw(at: actual, radius: 9, color: .white, in: ctx)
                }
                if studio.aligningCourt {
                    let corners = studio.courtClicks.map { coord($0.x, $0.y) }
                    for point in corners { RibbonTip.circle.draw(at: point, radius: 6, color: .white, in: ctx) }
                }
            }
        }.allowsHitTesting(false)
    }
}

// Frame coordinates inside this clipped layer use AppKit's bottom-left origin. The model and
// SwiftUI both use a top-left origin. The videoRect places the surface inside the same letterbox.
private final class MoviePoseDrawing {
    let layer = CALayer()
    let outline = CAShapeLayer(), limbs = CAShapeLayer(), dots = CAShapeLayer()
    let label = CATextLayer()
    private let side: String
    private let font = NSFont.systemFont(ofSize: 11, weight: .medium)
    private var lastPose: PlayerPose?
    private var lastCaption: String?
    private var lastSize = CGSize.zero

    init(_ side: String, color: Color) {
        self.side = side
        let ink = NSColor(color).cgColor
        layer.masksToBounds = true
        layer.isHidden = true
        for (shape, stroke, width) in [(outline, NSColor.black.withAlphaComponent(0.78).cgColor, PoseDrawing.outlineWidth),
                                       (limbs, ink, PoseDrawing.limbWidth)] {
            shape.strokeColor = stroke
            shape.lineWidth = width
            shape.fillColor = nil
            shape.lineCap = .round
            shape.lineJoin = .round
            layer.addSublayer(shape)
        }
        dots.fillColor = ink
        layer.addSublayer(dots)
        label.backgroundColor = NSColor.black.withAlphaComponent(0.8).cgColor
        label.cornerRadius = 4
        label.alignmentMode = .center
        label.isWrapped = false
        layer.addSublayer(label)
    }

    func show(_ pose: PlayerPose?, forecastLead: Double?, rect: CGRect, scale: CGFloat) {
        guard let pose, !rect.isEmpty else { layer.isHidden = true; return }
        let caption = forecastLead.map { "\(side) +\(StudioClock.lead($0)) s" }
        layer.frame = rect
        layer.isHidden = false
        label.contentsScale = scale
        for shape in [outline, limbs, dots] { shape.contentsScale = scale }
        guard pose != lastPose || rect.size != lastSize || caption != lastCaption else { return }
        lastPose = pose
        lastSize = rect.size
        lastCaption = caption
        func point(_ p: PlayerPoint) -> CGPoint {
            CGPoint(x: p.x * rect.width, y: (1 - p.y) * rect.height)
        }
        let paths = PoseDrawing.paths(pose, point: point)
        let dash = forecastLead.map { _ in PoseDrawing.predictedDash.map { NSNumber(value: Double($0)) } }
        for shape in [outline, limbs] {
            shape.frame = layer.bounds
            shape.path = paths.limbs
            shape.lineDashPattern = dash
        }
        dots.frame = layer.bounds
        dots.path = paths.dots
        guard let caption, let head = pose.joints[.nose] ?? pose.joints[.neck] else { label.isHidden = true; return }
        let anchor = point(head)
        let text = NSAttributedString(string: caption, attributes: [.font:font, .foregroundColor:NSColor.white])
        let width = ceil(text.size().width) + 8, height = ceil(text.size().height) + 4
        let x = min(max(1, anchor.x + 3), max(1, rect.width - width - 1))
        let y = min(max(2, anchor.y - height / 2), max(2, rect.height - height - 2))
        label.frame = CGRect(x: x, y: y, width: width, height: height)
        label.string = text
        label.isHidden = false
    }
}

private final class MovieLayerView: NSView {
    let movie = AVPlayerLayer()
    private weak var studio: Studio?
    private weak var item: AVPlayerItem?
    private var video: AVPlayerItemVideoOutput?
    private var link: CADisplayLink?
    private var shownPTS = CMTime.invalid
    private let trailBorder = CAShapeLayer(), trail = CAShapeLayer()
    private let ringBorder = CAShapeLayer(), ring = CAShapeLayer()
    private lazy var ink = [trailBorder, trail, ringBorder, ring]
    private let nearFigure = MoviePoseDrawing("Near", color: PlayerTrailColor.near)
    private let farFigure = MoviePoseDrawing("Far", color: PlayerTrailColor.far)

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        movie.videoGravity = .resizeAspect
        layer?.backgroundColor = NSColor.black.cgColor
        layer?.addSublayer(movie)
        for (shape, color, width) in [(trailBorder, NSColor.black.withAlphaComponent(0.7), 3.0),
                                       (trail, NSColor.white.withAlphaComponent(0.9), 1.4),
                                       (ringBorder, NSColor.black, 3.4), (ring, NSColor.white, 1.6)] {
            shape.strokeColor = color.cgColor
            shape.lineWidth = width
            shape.fillColor = nil
            shape.lineCap = .round
            shape.lineJoin = .round
            layer?.addSublayer(shape)
        }
        layer?.addSublayer(nearFigure.layer)
        layer?.addSublayer(farFigure.layer)
    }
    required init?(coder: NSCoder) { nil }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        movie.frame = bounds
        for shape in ink {
            shape.frame = bounds
            shape.contentsScale = window?.backingScaleFactor ?? 1
        }
        CATransaction.commit()
        shownPTS = .invalid
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window == nil { stopTracking() }
        else if let studio { configure(studio) }
    }

    func configure(_ studio: Studio) {
        self.studio = studio
        if movie.player !== studio.player { movie.player = studio.player }
        guard window != nil, studio.playsMovieBall || studio.playsMoviePoses,
              let current = studio.player.currentItem else { stopTracking(); return }
        if item !== current {
            stopTracking()
            let source = AVPlayerItemVideoOutput(pixelBufferAttributes: nil)
            source.suppressesPlayerRendering = false
            current.add(source)
            item = current
            video = source
        }
        // Changing overlay settings also clears the old appearance between video frames.
        if !studio.playsMoviePoses || !studio.playsMovieBall {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            if !studio.playsMoviePoses {
                nearFigure.layer.isHidden = true
                farFigure.layer.isHidden = true
            }
            if !studio.playsMovieBall { for shape in ink { shape.path = nil } }
            CATransaction.commit()
        }
        if link == nil {
            let driver = displayLink(target: self, selector: #selector(refreshOverlays(_:)))
            driver.add(to: .main, forMode: .common)
            link = driver
        }
    }

    func stopTracking() {
        link?.invalidate()
        link = nil
        if let video { item?.remove(video) }
        video = nil
        item = nil
        shownPTS = .invalid
        guard ring.path != nil || trail.path != nil || !nearFigure.layer.isHidden || !farFigure.layer.isHidden else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for shape in ink { shape.path = nil }
        nearFigure.layer.isHidden = true
        farFigure.layer.isHidden = true
        CATransaction.commit()
    }

    @objc private func refreshOverlays(_ display: CADisplayLink) {
        guard let studio, studio.playsMovieBall || studio.playsMoviePoses,
              let video, item === studio.player.currentItem else { stopTracking(); return }
        let next = video.itemTime(forHostTime: display.targetTimestamp)
        var pts = CMTime.invalid
        guard next.isNumeric, video.hasNewPixelBuffer(forItemTime: next),
              video.copyPixelBuffer(forItemTime: next, itemTimeForDisplay: &pts) != nil,
              pts.isNumeric, !shownPTS.isNumeric || CMTimeCompare(pts, shownPTS) != 0 else { return }
        presentOverlays(at: pts, from: studio)
    }

    private func presentOverlays(at pts: CMTime, from studio: Studio) {
        shownPTS = pts
        let stamp = pts.seconds
        let marks = studio.playsMovieBall ? studio.displayedObservationTrail(at: stamp) : []
        let rect = movie.videoRect.isEmpty ? bounds : movie.videoRect
        let geometry = BallDisplayTrail(marks, through: stamp, source: .detector(frameInterval: studio.frameDuration))
        let path = geometry.path(in: rect, bottomLeft: true)
        func location(of mark: BallObservation) -> CGPoint? {
            guard let x = mark.x, let y = mark.y, mark.isVisible else { return nil }
            return BallDisplayTrail.pixel(CGPoint(x: x, y: y), in: rect, bottomLeft: true)
        }
        let painted = marks.last.flatMap { abs($0.time - stamp) <= 0.000001 ? $0 : nil }
        let circle = painted.flatMap(location).map { point in
            CGPath(ellipseIn: CGRect(x: point.x - 4.2, y: point.y - 4.2, width: 8.4, height: 8.4), transform: nil)
        }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        trailBorder.path = path.isEmpty ? nil : path
        trail.path = trailBorder.path
        ringBorder.path = circle
        ring.path = circle
        let future = studio.figureMode == .predicted && studio.allowsShotForecast(at: stamp + 1e-7)
        let figures = studio.playsMoviePoses
            ? (future ? studio.predictedPose(at: stamp + 1e-7) : studio.playerPoseFrame(at: stamp + 1e-7)) : nil
        let lead = future ? studio.poseLead : nil
        let scale = window?.backingScaleFactor ?? 1
        nearFigure.show(figures?.nearPose, forecastLead: lead, rect: rect, scale: scale)
        farFigure.show(figures?.farPose, forecastLead: lead, rect: rect, scale: scale)
        CATransaction.commit()
        // The movie layer has committed its overlays for this decoded frame.
    }
}

private struct MovieSurface: NSViewRepresentable {
    @ObservedObject var studio: Studio
    func makeNSView(context: Context) -> MovieLayerView {
        let view = MovieLayerView()
        view.configure(studio)
        return view
    }
    func updateNSView(_ view: MovieLayerView, context: Context) { view.configure(studio) }
    static func dismantleNSView(_ view: MovieLayerView, coordinator: ()) { view.stopTracking() }
}

struct PlayerView: View {
    @ObservedObject var studio: Studio

    var body: some View {
        GeometryReader { geometry in
            let scale = min(geometry.size.width / studio.size.width, geometry.size.height / studio.size.height)
            let w = studio.size.width * scale
            let h = studio.size.height * scale
            ZStack {
                Color.black
                ZStack {
                    MovieSurface(studio: studio)
                    if !studio.isPlaying, let frame = studio.pausedFrame {
                        Image(decorative: frame, scale: 1).resizable().interpolation(.high)
                            .allowsHitTesting(false)
                    }
                    if studio.markingBounce {
                        Color.clear.allowsHitTesting(false)
                    } else if let m = studio.bounceOverlay {
                        // Only on the actual marked frame. Shapes distinguish the two positions without color.
                        Canvas { ctx, size in
                            func screen(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x*size.width, y: p.y*size.height) }
                            let actual = screen(m.ground), predicted = screen(m.predicted)
                            let link = Path { $0.move(to: predicted); $0.addLine(to: actual) }
                            ctx.stroke(link, with: .color(.black.opacity(0.75)), lineWidth: 3)
                            ctx.stroke(link, with: .color(.white), style: StrokeStyle(lineWidth: 1.5, dash: [4, 4]))
                            let marks = Path { path in
                                path.addEllipse(in: CGRect(x: predicted.x-8, y: predicted.y-4, width: 16, height: 8))
                                path.move(to: CGPoint(x: actual.x-6,y: actual.y)); path.addLine(to: CGPoint(x: actual.x+6,y: actual.y))
                                path.move(to: CGPoint(x: actual.x,y: actual.y-6)); path.addLine(to: CGPoint(x: actual.x,y: actual.y+6))
                            }
                            ctx.stroke(marks, with: .color(.black), lineWidth: 4)
                            ctx.stroke(marks, with: .color(.white), lineWidth: 2)
                        }.allowsHitTesting(false)
                    } else if let guide = studio.visibleCourtGuide {
                        CourtGuideOverlay(guide: guide)
                    } else {
                        Trails(studio: studio, size: CGSize(width: w, height: h))
                    }
                    if (studio.placingPoint), let draft = studio.pointDraft {
                        ZStack {
                            Circle().stroke(.black, lineWidth: 4)
                            Circle().stroke(.white, lineWidth: 2)
                        }
                        .frame(width: 12, height: 12)
                        .position(x: draft.x * w, y: draft.y * h)
                        .allowsHitTesting(false).accessibilityHidden(true)
                    }

                }
                .frame(width: w, height: h)
                .contentShape(Rectangle())
                .onTapGesture(coordinateSpace: .local) { point in
                    if studio.placingPoint {
                        let position = CGPoint(x: point.x / w, y: point.y / h)
                        guard studio.canPlacePoint, (0...1).contains(position.x), (0...1).contains(position.y) else { return }
                        studio.pointDraft = position
                        studio.placePoint(x: position.x, y: position.y)
                    } else { studio.togglePlayback() }
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Match video")
            .accessibilityValue(frameDescription)
            .accessibilityAddTraits(.isImage)
        }
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private var frameDescription: String {
        if studio.markingBounce { return "Marking first ground contact. Forecast overlays are hidden. Step to the contact frame and place the point where the ball touches the court." }
        if let m = studio.bounceOverlay { return "First bounce review. Oval marks the estimate. Cross marks your ground contact. " + m.summary }
        var parts = [StudioClock.time(studio.time, precise: true)]
        if studio.isSeeking { return parts[0] + ". Seeking" }
        if studio.visibleCourtGuide != nil {
            return parts[0] + ". Court alignment check. Dashed service boxes and a 0.914 meter bracket at the center net strap. Forecasts are hidden."
        }
        if studio.showObservations && studio.showsMovieBall {
            if let ball = studio.observedBallTrail.last, ball.isVisible, let x = ball.x, let y = ball.y {
                parts.append(String(format: "Recent ball at %.0f percent across, %.0f percent down", x*100, y*100))
            } else { parts.append("No recent ball position") }
        }
        if let review = studio.reviewDescription { parts.append(review) }
        if let cursor = studio.heldCursor {
            parts.append(String(format: "Held forecast at plus %.2f seconds, %.0f percent across and %.0f percent down",
                                cursor.elapsed, 100*cursor.point.x, 100*cursor.point.y))
        }
        if let gap = studio.heldBallFrame { parts.append("Frame gap. " + gap.summary) }
        if studio.showsTimedBallTrail, let end = studio.movieBallPath(for: studio.method).last {
            parts.append("Predicted ball positions through \(StudioClock.lead(end.horizon)) seconds")
        } else if !studio.isCheckingPose, !studio.isLaterBallFrame, let flight = studio.flight(for: studio.method), let bounce = flight.landing {
            parts.append(String(format: "Estimated bounce at %.0f percent across, %.0f percent down",
                                bounce.x*100, bounce.y*100))
            if studio.showRebound && !flight.reboundSamples.isEmpty { parts.append("Dashed line shows a possible rebound") }
        }
        if studio.showsMovieFigures {
            let position = studio.playsMoviePoses ? studio.player.currentTime().seconds : studio.time
            let future = (studio.figureMode == .predicted && studio.allowsShotForecast(at: position)) || studio.isCheckingPose
            let frame = future ? studio.predictedPose(at: position) : studio.playerPoseFrame(at: position)
            parts.append(future ? "Predicted figures, plus \(StudioClock.lead(studio.poseLead)) seconds" : "Video figures")
            for (name, pose) in [("Near", frame?.nearPose), ("Far", frame?.farPose)] {
                parts.append("\(name) player. " + PoseDrawing.description(pose))
            }
        }
        return parts.joined(separator: ". ")
    }
}

// Native text entry keeps Mac editing, tab traversal and assistive technologies on the same fields.
struct PointEntryView: NSViewRepresentable {
    @ObservedObject var studio: Studio
    func makeNSView(context: Context) -> PointEntryForm { PointEntryForm(studio: studio) }
    func updateNSView(_ form: PointEntryForm, context: Context) { form.refresh() }
}

final class PointEntryForm: NSStackView, NSTextFieldDelegate {
    private let studio: Studio
    private let across = NSTextField(string: "50")
    private let down = NSTextField(string: "50")
    private let place = NSButton(title: "", target: nil, action: nil)
    private let undoCorner = NSButton(title: "Undo corner", target: nil, action: nil)

    init(studio: Studio) {
        self.studio = studio
        super.init(frame: .zero)
        orientation = .vertical
        alignment = .leading
        spacing = 4
        // Keep both fields readable when the sidebar and inspector share a small window.
        let fields = NSStackView(), actions = NSStackView()
        for row in [fields, actions] {
            row.orientation = .horizontal
            row.alignment = .centerY
            row.spacing = 6
            addArrangedSubview(row)
        }
        for (field, caption, name) in [
            (across, "X %", "Horizontal position, percent from left"),
            (down, "Y %", "Vertical position, percent from top")
        ] {
            let label = NSTextField(labelWithString: caption)
            label.setAccessibilityElement(false)
            field.delegate = self
            field.setAccessibilityLabel(name)
            field.cell?.setAccessibilityLabel(name)
            field.toolTip = name + ". Enter a number from 0 to 100."
            field.widthAnchor.constraint(equalToConstant: 50).isActive = true
            fields.addArrangedSubview(label)
            fields.addArrangedSubview(field)
        }
        place.keyEquivalent = "\r"
        place.keyEquivalentModifierMask = [.command]
        place.bezelStyle = .rounded
        place.target = self
        place.action = #selector(confirm)
        place.toolTip = "Place this point (Command-Return)"
        actions.addArrangedSubview(place)
        undoCorner.target = self
        undoCorner.action = #selector(undoLastCorner)
        undoCorner.bezelStyle = .rounded
        undoCorner.setAccessibilityLabel("Undo last court corner")
        undoCorner.cell?.setAccessibilityLabel("Undo last court corner")
        actions.addArrangedSubview(undoCorner)
        across.nextKeyView = down
        down.nextKeyView = place
        place.nextKeyView = undoCorner
        refresh()
    }
    required init?(coder: NSCoder) { nil }

    private func percent(_ field: NSTextField) -> Double? {
        let separator = Locale.current.decimalSeparator ?? "."
        let text = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: separator, with: ".")
        guard let n = Double(text), n.isFinite, (0...100).contains(n) else { return nil }
        return n / 100
    }

    private var point: CGPoint? {
        guard let x = percent(across), let y = percent(down) else { return nil }
        return CGPoint(x: x, y: y)
    }

    func refresh() {
        // A click in the video also moves the marker and populates the editable percentages.
        if let draft = studio.pointDraft, point.map({
            max(abs(draft.x - $0.x), abs(draft.y - $0.y)) > 0.0000001
        }) ?? true {
            across.stringValue = (Double(draft.x) * 100).formatted(.number.grouping(.never).precision(.fractionLength(0...6)))
            down.stringValue = (Double(draft.y) * 100).formatted(.number.grouping(.never).precision(.fractionLength(0...6)))
        }
        let title = studio.aligningCourt ? "Place " + studio.courtCornerName + " corner" : (studio.markingBounce ? "Place ground contact" : "Place ball mark")
        place.title = title
        place.setAccessibilityLabel(title)
        place.cell?.setAccessibilityLabel(title)
        place.isEnabled = studio.canPlacePoint && point != nil
        undoCorner.isHidden = !studio.aligningCourt
        undoCorner.isEnabled = studio.aligningCourt && studio.canPlacePoint && !studio.courtClicks.isEmpty
    }

    @objc private func undoLastCorner() { studio.undoCourtCorner() }

    func controlTextDidChange(_ notification: Notification) {
        studio.pointDraft = point
        refresh()
    }

    @objc private func confirm() {
        guard let p = point, studio.canPlacePoint else { return }
        studio.placePoint(x: p.x, y: p.y)
    }

    // Handle the shortcut within the displayed form, including while a text field is being edited.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection([.command, .shift, .control, .option])
        if event.type == .keyDown && flags == .command && event.charactersIgnoringModifiers == "\r" {
            if event.isARepeat { return true }
            guard place.isEnabled, studio.canPlacePoint, point != nil else { return false }
            return place.sendAction(place.action, to: place.target)
        }
        return super.performKeyEquivalent(with: event)
    }
}

struct Transport: View {
    @ObservedObject var studio: Studio
    var body: some View {
        VStack(spacing: 9) {
            HStack(spacing: 12) {
                Text(StudioClock.time(studio.time, precise: true))
                    .accessibilityLabel("Playhead").accessibilityValue(StudioClock.time(studio.time, precise: true))
                Slider(value: Binding(get: { studio.time }, set: { studio.seek($0) }),
                       in: 0...max(0.01, studio.duration)) { Text("Video timeline") }
                    .controlSize(.small)
                    .labelsHidden()
                    .accessibilityRepresentation {
                        // VoiceOver moves in seconds while mouse scrubbing stays continuous.
                        Slider(value: Binding(get: { studio.time }, set: { studio.seek($0) }),
                               in: 0...max(1, studio.duration), step: 1) { Text("Video timeline") }
                            .accessibilityValue(StudioClock.time(studio.time, precise: true))
                    }
                Text(StudioClock.time(studio.duration))
                    .accessibilityLabel("Movie length").accessibilityValue(StudioClock.time(studio.duration))
            }
            .monospacedDigit().font(.callout.weight(.medium)).foregroundStyle(Color(nsColor: .labelColor))
            HStack(spacing: 16) {
                MenuChoice(title: "Playback speed", values: [0.25, 0.5, 1, 2],
                           selection: Binding(get: { Double(studio.rate) }, set: { studio.setRate(Float($0)) }),
                           spokenLabel: { [0.25: "Quarter speed", 0.5: "Half speed", 1: "Normal speed",
                                           2: "Double speed"][$0] ?? "\(StudioClock.lead($0)) times normal speed" }) {
                    "\(StudioClock.lead($0))×"
                }.fixedSize().help("Playback speed")
                Spacer()
                Button { studio.step(-1) } label: { Label("1s", systemImage: "gobackward").labelStyle(.titleAndIcon).font(.callout) }
                    .help("Back one second (←)").accessibilityLabel("Back one second")
                Button { studio.stepFrame(-1) } label: { Image(systemName: "backward.frame") }
                    .help("Previous frame (,)").accessibilityLabel("Previous frame")
                Button { studio.togglePlayback() } label: {
                    Image(systemName: studio.isPlaying ? "pause.fill" : "play.fill")
                        .frame(width: 34, height: 29)
                }.buttonStyle(.bordered).foregroundStyle(.primary)
                    .accessibilityLabel(studio.isPlaying ? "Pause" : "Play")
                Button { studio.stepFrame(1) } label: { Image(systemName: "forward.frame") }
                    .help("Next frame (.)").accessibilityLabel("Next frame")
                Button { studio.step(1) } label: { Label("1s", systemImage: "goforward").labelStyle(.titleAndIcon).font(.callout) }
                    .help("Forward one second (→)").accessibilityLabel("Forward one second")
                Spacer()
                Button {
                    if studio.audioClockUnavailable { studio.retryAudio() }
                    else { studio.muted.toggle() }
                } label: {
                    Image(systemName: studio.audioClockUnavailable ? "speaker.badge.exclamationmark" :
                        (studio.muted ? "speaker.slash" : "speaker.wave.2"))
                }.help(audioAction).accessibilityLabel(audioAction)
                Button {
                    studio.toggleMarking()
                } label: { Image(systemName: studio.marking ? "scope" : "pencil.tip.crop.circle") }
                .foregroundStyle(studio.marking ? Color.accentColor : .primary)
                .disabled(!studio.canMarkBall)
                .help("Mark ball positions on paused frames").accessibilityLabel("Mark ball positions")
            }.buttonStyle(.plain).font(.system(size: 16, weight: .medium))
            if studio.placingPoint {
                PointEntryView(studio: studio)
                    .id(studio.aligningCourt)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }.disabled(!studio.ready)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Playback controls")
    }

    private var audioAction: String {
        studio.audioClockUnavailable ? "Audio output unavailable. Click to retry sound." : (studio.muted ? "Unmute" : "Mute")
    }
}

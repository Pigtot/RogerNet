// Draw observed marks and issued forecasts in the movie's displayed coordinate system.
import AVFoundation
import SwiftUI
import QuartzCore

extension BallMethod {
    var trailColor: Color {
        switch self {
        case .transformer, .history: return Color(red: 0.92, green: 1, blue: 0.35)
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

private struct Trails: View {
    @ObservedObject var studio: Studio
    let size: CGSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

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
                if studio.showObservations {
                    let color = BallMethod.transformer.trailColor
                    var last: (point: CGPoint, time: Double)?
                    var points: [CGPoint] = []
                    var path = Path()
                    for mark in studio.history {
                        guard mark.isVisible, let x = mark.x, let y = mark.y else { last = nil; continue }
                        let location = coord(x,y)
                        if let last, mark.time - last.time <= 0.4 {
                            path.move(to: last.point)
                            path.addLine(to: location)
                        }
                        points.append(location)
                        last = (location, mark.time)
                    }
                    ctx.stroke(path, with: .color(.black.opacity(0.65)), lineWidth: 3)
                    ctx.stroke(path, with: .color(color.opacity(0.85)), lineWidth: 1.4)
                    for point in points { observedDot(point, color, radius: 2.4) }
                }

                let now = ContinuousClock.now
                func ribbon(_ current: [RibbonKnot], previous: [RibbonKnot], schedule: [Double],
                            color: Color, radius: CGFloat, issuedAt: ContinuousClock.Instant) {
                    let runs = ForecastRibbon.runs(current, schedule: schedule)
                    guard !runs.isEmpty else { return }
                    let elapsed = issuedAt.duration(to: now) / .seconds(1)
                    let oldOpacity = animating ? ForecastRibbon.previousOpacity(elapsed: elapsed) : 0
                    var fresh = ctx
                    if oldOpacity > 0, previous != current,
                       previous.map(\.time) == current.map(\.time) {
                        // Fade only like-for-like horizons. Studio clears old paths on cuts and seeks.
                        var old = ctx
                        old.opacity = oldOpacity
                        for run in ForecastRibbon.runs(previous, schedule: schedule) {
                            ForecastRibbon.draw(run, radius: radius, color: color, in: old)
                        }
                        fresh.opacity = 1 - oldOpacity
                    }
                    for run in runs { ForecastRibbon.draw(run, radius: radius, color: color, in: fresh) }
                }

                if studio.showPlayers {
                    let current = studio.drawnPlayers
                    let playerIssuedAt = studio.playerRevisionTime
                    func player(_ path: [PlayerPrediction], _ previous: [PlayerPrediction], color: Color,
                                tip: RibbonTip, label: String) {
                        guard let first = path.first, let end = path.last, end.horizon > 0 else { return }
                        func knots(_ values: [PlayerPrediction]) -> [RibbonKnot] {
                            values.map { RibbonKnot(time: $0.horizon, point: coord($0.x,$0.y)) }
                        }
                        ribbon(knots(path), previous: knots(previous), schedule: [0] + PlayerMotion.horizons,
                               color: color, radius: 5, issuedAt: playerIssuedAt)
                        let start = coord(first.x, first.y)
                        tip.draw(at: coord(end.x, end.y), radius: 5, color: color, in: ctx)
                        guard first.horizon == 0, bounds.contains(start) else { return }
                        observedDot(start, color, radius: 3)
                        let text = ctx.resolve(Text(label).font(.system(size: 10, weight: .bold)).foregroundStyle(.white))
                        let labelSize = text.measure(in: CGSize(width: 90, height: 24))
                        let lx = max(0, min(size.width - labelSize.width - 8, start.x + 7))
                        let ly = max(0, min(size.height - labelSize.height - 4, start.y + 3))
                        let rect = CGRect(x: lx, y: ly, width: labelSize.width+8, height: labelSize.height+4)
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 4), with: .color(.black.opacity(0.67)))
                        ctx.draw(text, at: CGPoint(x: rect.midX, y: rect.midY))
                    }
                    player(current.near, studio.lastPlayerPaths.near, color: PlayerTrailColor.near,
                           tip: .circle, label: "Near")
                    player(current.far, studio.lastPlayerPaths.far, color: PlayerTrailColor.far,
                           tip: .diamond, label: "Far")
                }

                let methods = studio.comparingModels ? studio.availableMethods : [studio.method]
                var ends: [(BallMethod, CGPoint)] = []
                for method in methods {
                    let path = studio.comparingModels ? studio.path(for: method) : studio.ballTrail
                    guard let end = path.last, end.horizon > 0 else { continue }
                    let previous = studio.comparingModels ? studio.lastAlternatives[method] ?? [] : studio.lastBallPath
                    func knots(_ values: [ForecastPoint]) -> [RibbonKnot] {
                        values.map { RibbonKnot(time: $0.horizon, point: coord($0.x,$0.y)) }
                    }
                    ribbon(knots(path), previous: knots(previous), schedule: [0] + Studio.leads,
                           color: method.trailColor, radius: studio.comparingModels ? 4.3 : 6.2,
                           issuedAt: studio.ballRevisionTime)
                    if !studio.comparingModels {
                        for point in path.dropLast() where point.horizon > 0 {
                            RibbonTip.circle.draw(at: coord(point.x, point.y), radius: 2.5, color: method.trailColor, in: ctx)
                        }
                    }
                    ends.append((method, coord(end.x, end.y)))
                }
                // Draw all terminal markers above the full set of ribbons in comparison mode.
                for (method, end) in ends {
                    method.trailTip.draw(at: end, radius: 6, color: method.trailColor, in: ctx)
                }
                if let mark = studio.displayedScoringMark, let x = mark.x, let y = mark.y {
                    // Leave the actual ball visible inside the review ring.
                    let point = coord(x, y)
                    let ring = RibbonTip.circle.path(at: point, radius: 9)
                    ctx.stroke(ring, with: .color(.black.opacity(0.9)), lineWidth: 4.5)
                    ctx.stroke(ring, with: .color(.white), lineWidth: 2)
                }
            }
        }.allowsHitTesting(false)
    }
}

private final class MovieLayerView: NSView {
    let movie = AVPlayerLayer()
    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        movie.videoGravity = .resizeAspect
        layer?.backgroundColor = NSColor.black.cgColor
        layer?.addSublayer(movie)
    }
    required init?(coder: NSCoder) { nil }
    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        movie.frame = bounds
        CATransaction.commit()
    }
}

private struct MovieSurface: NSViewRepresentable {
    let player: AVPlayer
    func makeNSView(context: Context) -> MovieLayerView {
        let view = MovieLayerView()
        view.movie.player = player
        return view
    }
    func updateNSView(_ view: MovieLayerView, context: Context) {
        if view.movie.player !== player { view.movie.player = player }
    }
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
                    MovieSurface(player: studio.player)
                    if !studio.isPlaying, let frame = studio.pausedFrame {
                        Image(decorative: frame, scale: 1).resizable().interpolation(.high)
                            .allowsHitTesting(false)
                    }
                    Trails(studio: studio, size: CGSize(width: w, height: h))

                }
                .frame(width: w, height: h)
                .contentShape(Rectangle())
                .onTapGesture(coordinateSpace: .local) { point in
                    if studio.marking { studio.mark(x: point.x / w, y: point.y / h) }
                    else { studio.togglePlayback() }
                }
            }
            .accessibilityLabel("Match video, \(StudioClock.time(studio.time, precise: true))")
        }
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

struct Transport: View {
    @ObservedObject var studio: Studio
    var body: some View {
        VStack(spacing: 9) {
            HStack(spacing: 12) {
                Text(StudioClock.time(studio.time, precise: true))
                Slider(value: Binding(get: { studio.time }, set: { studio.seek($0) }),
                       in: 0...max(0.01, studio.duration))
                    .controlSize(.small).accessibilityLabel("Video timeline")
                Text(StudioClock.time(studio.duration))
            }
            .monospacedDigit().font(.caption)
            HStack(spacing: 16) {
                Menu {
                    ForEach([0.25, 0.5, 1.0, 2.0], id: \.self) { speed in
                        Button("\(StudioClock.lead(speed))×") { studio.setRate(Float(speed)) }
                    }
                } label: { Text("\(StudioClock.lead(Double(studio.rate)))×") }
                .fixedSize().menuStyle(.borderlessButton).help("Playback speed")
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
                    studio.pause()
                    studio.refreshStill()
                    studio.marking.toggle()
                } label: { Image(systemName: studio.marking ? "scope" : "pencil.tip.crop.circle") }
                .foregroundStyle(studio.marking ? Color.accentColor : .primary)
                .help("Mark ball positions on paused frames").accessibilityLabel("Mark ball positions")
            }.buttonStyle(.plain).font(.system(size: 16, weight: .medium))
        }.disabled(!studio.ready)
    }

    private var audioAction: String {
        studio.audioClockUnavailable ? "Audio output unavailable. Click to retry sound." : (studio.muted ? "Unmute" : "Mute")
    }
}

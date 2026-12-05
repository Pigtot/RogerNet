// Body Forecast window: read a paused player's last second with Vision, forecast the next second
// of their whole body, then (only after the forecast is saved) read what the body really did.
import SwiftUI
import simd

@MainActor
final class BodyForecastModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case reading(Double)
        case ready
        case failed(String)
    }

    enum Viewpoint: String, CaseIterable, Identifiable {
        case front = "Front", side = "Side"
        var id: Self { self }
    }

    static let horizons = [0.2, 0.5, 1.0]

    @Published var side: CourtSide = .near
    @Published var viewpoint: Viewpoint = .front
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var forecast: BodyForecast?
    @Published private(set) var forecastSide: CourtSide?
    @Published private(set) var coverage: (found: Int, frames: Int)?
    /// Vision's reading of the second after the cutoff, filled only by `reveal()`.
    @Published private(set) var measured: [Double: BodyPose]?
    @Published private(set) var revealing = false

    let forecaster: BodyForecaster?
    let loadIssue: String?
    private var work: Task<Void, Never>?
    private var source: (movie: URL, rows: [PlayerPair])?

    init(resources: URL? = Bundle.main.resourceURL) {
        let urls = [resources?.appendingPathComponent("LocalStudy"), resources]
            .compactMap { $0?.appendingPathComponent("BodyForecast.mlmodelc") }
        guard let url = urls.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            forecaster = nil
            loadIssue = "This build has no body model. Export it with rogernet.motion.export_coreml."
            return
        }
        do {
            forecaster = try BodyForecaster(modelURL: url)
            loadIssue = nil
        } catch {
            forecaster = nil
            loadIssue = "Couldn’t load the body model. " + error.localizedDescription
        }
    }

    var busy: Bool { if case .reading = phase { return true }; return revealing }

    func clear() {
        work?.cancel()
        phase = .idle
        forecast = nil
        measured = nil
        coverage = nil
        revealing = false
    }

    /// Read the second before `cutoff` and forecast the next one. Nothing after the cutoff is read.
    func run(movie: URL, cutoff: Double, rows: [PlayerPair]) {
        guard let forecaster else { return }
        clear()
        let side = side
        source = (movie, rows)
        phase = .reading(0)
        work = Task { [weak self] in
            do {
                let scan = try await BodyPoseScanner.scan(
                    movie: movie, from: cutoff - 1.04, to: cutoff, side: side, feet: rows,
                    progress: { value in Task { @MainActor in
                        if case .reading = self?.phase { self?.phase = .reading(value) }
                    } })
                try Task.checkCancellation()
                self?.coverage = (scan.samples.count, scan.frames)
                guard let history = BodyPoseScanner.resample(scan.samples, endingAt: cutoff) else {
                    throw StudioError(rows.isEmpty
                        ? "This movie has no player track yet. Play it with player paths on, then pause again."
                        : "Vision lost the \(side.rawValue.lowercased()) for too long in the last second. Try another frame.")
                }
                let result = try forecaster.forecast(history: history, cutoff: cutoff)
                self?.forecast = result
                self?.forecastSide = side
                self?.phase = .ready
            } catch is CancellationError {
            } catch {
                self?.phase = .failed(error.localizedDescription)
            }
        }
    }

    /// Read the second after the cutoff. Runs only once a forecast exists, so it cannot change it.
    func reveal() {
        guard let forecast, let side = forecastSide, let source, measured == nil else { return }
        revealing = true
        work = Task { [weak self] in
            defer { self?.revealing = false }
            guard let scan = try? await BodyPoseScanner.scan(
                movie: source.movie, from: forecast.cutoff, to: forecast.cutoff + 1.02, side: side, feet: source.rows)
            else { return }
            var seen: [Double: BodyPose] = [:]
            for h in Self.horizons {
                if let pose = BodyPoseScanner.measured(scan.samples, at: forecast.cutoff + h) { seen[h] = pose }
            }
            self?.measured = seen
        }
    }
}

struct BodyForecastView: View {
    @ObservedObject var studio: Studio
    @StateObject private var model: BodyForecastModel

    @MainActor init(studio: Studio, model: BodyForecastModel? = nil) {
        self.studio = studio
        _model = StateObject(wrappedValue: model ?? BodyForecastModel())
    }

    private var color: Color { (model.forecastSide ?? model.side) == .near ? PlayerTrailColor.near : PlayerTrailColor.far }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Picker("Player", selection: $model.side) {
                    ForEach(CourtSide.allCases) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).frame(width: 230).labelsHidden()
                Button("Forecast from This Frame") {
                    guard let clip = studio.clip else { return }
                    studio.pause()
                    model.run(movie: clip.url, cutoff: studio.time, rows: studio.playerRows)
                }
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(studio.clip == nil || model.forecaster == nil || model.busy)
                Spacer()
                Picker("View", selection: $model.viewpoint) {
                    ForEach(BodyForecastModel.Viewpoint.allCases) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).frame(width: 130).labelsHidden()
            }
            status.font(.callout)
            HStack(spacing: 10) {
                panel(title: "At the cutoff", pose: model.forecast?.observed, measured: nil, trail: [])
                ForEach(BodyForecastModel.horizons, id: \.self) { h in
                    let pose = model.forecast?.pose(after: h)
                    let trail = model.forecast.map { f in f.frames.prefix(Int((h * f.fps).rounded())).map { $0[BodySkeleton.rightWrist] } } ?? []
                    panel(title: String(format: "+%.1f s", h), pose: pose, measured: model.measured?[h], trail: trail)
                }
            }
            HStack(spacing: 14) {
                Label("Forecast", systemImage: "figure.stand").foregroundStyle(color)
                Label("Vision reading", systemImage: "figure.stand").foregroundStyle(.secondary)
                Label("Racket-hand path", systemImage: "scribble").foregroundStyle(color.opacity(0.7))
                Spacer()
                Button(model.revealing ? "Reading the Next Second…" : "Compare with the Next Second") { model.reveal() }
                    .disabled(model.forecast == nil || model.measured != nil || model.busy)
            }.font(.caption)
            Text(footnote).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(minWidth: 720, minHeight: 380)
        .background(Color(nsColor: .windowBackgroundColor))
        .onChange(of: studio.clip?.id) { model.clear() }
    }

    @ViewBuilder private var status: some View {
        switch model.phase {
        case .idle:
            Text(model.loadIssue ?? "Pause on a frame, choose a player, then forecast. Vision reads the last second of the body, and the network predicts the next second.")
                .foregroundStyle(model.loadIssue == nil ? .secondary : Color.red)
        case .reading(let value):
            ProgressView(value: value) { Text("Reading the last second with Vision…") }
        case .failed(let message):
            Text(message).foregroundStyle(.red)
        case .ready:
            if let f = model.forecast, let c = model.coverage {
                Text("Forecast issued at \(StudioClock.time(f.cutoff, precise: true)). Vision found the player in \(c.found) of \(c.frames) frames.")
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var footnote: String {
        var parts = ["Shapes are drawn around the hips, as Apple Vision reports them, so turning and running across the court are not shown."]
        if let f = model.forecaster, let e = f.heldOutError["0.5s"] {
            parts.append(String(format: "On %d motion-capture players it never trained on, joints were off by %.0f mm on average 0.5 s ahead.", f.heldOutPeople, e))
        }
        parts.append("The comparison uses Vision’s reading of the next second, which is an estimate itself.")
        return parts.joined(separator: " ")
    }

    private func panel(title: String, pose: BodyPose?, measured: BodyPose?, trail: [SIMD3<Double>]) -> some View {
        VStack(spacing: 4) {
            Text(title).font(.caption.weight(.semibold))
            SkeletonCanvas(pose: pose, measured: measured, reference: model.forecast?.observed,
                           trail: trail, color: color, viewpoint: model.viewpoint)
                .frame(minWidth: 150, minHeight: 210)
                .background(RoundedRectangle(cornerRadius: 6).fill(.secondary.opacity(0.08)))
            if let pose, let measured {
                Text(String(format: "off by %.0f mm", BodySkeleton.shapeError(pose, measured)))
                    .font(.caption.monospacedDigit())
            } else {
                Text(" ").font(.caption)
            }
        }
    }
}

/// Front view: the viewer faces the player (screen right = the player's left). Side view: the
/// viewer stands at the player's right (screen right = the way the hips face). Same scale everywhere.
struct SkeletonCanvas: View {
    let pose: BodyPose?
    let measured: BodyPose?
    let reference: BodyPose?
    let trail: [SIMD3<Double>]
    let color: Color
    let viewpoint: BodyForecastModel.Viewpoint

    var body: some View {
        Canvas { context, size in
            let scale = min(size.width / 1.9, size.height / 2.15)
            let origin = CGPoint(x: size.width / 2, y: size.height * 0.45)
            func screen(_ p: SIMD3<Double>) -> CGPoint {
                let across = viewpoint == .front ? p.y : p.x
                return CGPoint(x: origin.x + across * scale, y: origin.y - p.z * scale)
            }
            func draw(_ pose: BodyPose, _ shading: GraphicsContext.Shading, width: Double, dash: [CGFloat] = []) {
                var path = Path()
                for (a, b) in BodySkeleton.bones {
                    path.move(to: screen(pose[a]))
                    path.addLine(to: screen(pose[b]))
                }
                context.stroke(path, with: shading, style: StrokeStyle(lineWidth: width, lineCap: .round, dash: dash))
                context.fill(Path(ellipseIn: CGRect(x: screen(pose[10]).x - 4, y: screen(pose[10]).y - 4, width: 8, height: 8)), with: shading)
            }
            guard let pose else { return }
            if let reference { draw(reference, .color(.secondary.opacity(0.28)), width: 2) }
            if trail.count > 1 {
                var path = Path()
                path.addLines(trail.map(screen))
                context.stroke(path, with: .color(color.opacity(0.7)), style: StrokeStyle(lineWidth: 1.4, dash: [3, 3]))
            }
            if let measured { draw(measured, .color(.primary.opacity(0.75)), width: 1.6, dash: [2, 3]) }
            draw(pose, .color(color), width: 2.6)
        }
        .accessibilityLabel(measured == nil ? "Forecast body pose" : "Forecast and measured body pose")
    }
}

/// Playback-menu item that opens the Body Forecast window.
struct BodyForecastMenuItem: View {
    @Environment(\.openWindow) private var openWindow
    var body: some View {
        Button("Forecast Player Body…") { openWindow(id: "body-forecast") }
            .keyboardShortcut("b", modifiers: [.command, .shift])
    }
}

// Select a ball model, inspect its target, and compare a held forecast during playback.
import Charts
import SwiftUI

struct ForecastInspector: View {
    @ObservedObject var studio: Studio

    private var methodNote: String {
        switch studio.method {
        case .transformer:
            return studio.usesSpecialist ? "RogerNet v2 follows the ball’s motion and its position in the picture. A specialist handles 0.5 s." : "Seven positions from the last second of ball marks."
        case .pinn: return "A match-trained readout uses features from a free-flight PINN."
        case .gru: return "A recurrent network reads ball marks in time order."
        case .history: return "Uses completed plays in this movie, or the last mark when history is short."
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 17) {
                Text("Forecast").font(.headline)
                VStack(alignment: .leading, spacing: 7) {
                    if studio.availableMethods.count > 1 {
                        Toggle("Compare models", isOn: Binding(get: { studio.comparingModels }, set: studio.setComparison))
                            .toggleStyle(.switch).controlSize(.small)
                    }
                    if studio.comparingModels {
                        ForEach(studio.availableMethods, id: \.self) { kind in
                            HStack {
                                TrailSwatch(color: kind.trailColor, tip: kind.trailTip)
                                Text(kind.rawValue)
                                Spacer()
                                if let end = studio.frozen?.alternatives[kind]?.last, let miss = studio.miss(of: end) {
                                    Text(String(format: "%.0f px", miss)).monospacedDigit()
                                        .accessibilityLabel(String(format: "Missed by %.0f pixels", miss))
                                }
                            }.font(.caption)
                        }
                    } else {
                        Text("Ball model").font(.subheadline.weight(.medium))
                        Picker("Ball model", selection: Binding(get: { studio.method }, set: studio.selectMethod)) {
                            ForEach(studio.availableMethods, id: \.self) { Text($0.rawValue).tag($0) }
                        }.labelsHidden().accessibilityLabel("Ball model")
                        Text(methodNote).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
                VStack(alignment: .leading, spacing: 7) {
                    Text("Ball look-ahead").font(.subheadline.weight(.medium))
                    Picker("Ball look-ahead", selection: Binding(get: { studio.lead }, set: {
                        if studio.frozen != nil { studio.hold() }
                        studio.lead = $0
                    })) {
                        ForEach(Studio.leads, id: \.self) { v in Text("\(StudioClock.lead(v)) s").tag(v) }
                    }.labelsHidden().accessibilityLabel("Ball look-ahead")
                }
                if studio.clip != nil {
                    BallHeightPlot(studio: studio)
                }
                Divider()
                VStack(alignment: .leading, spacing: 6) {
                    Text("Target time").font(.caption).foregroundStyle(.secondary)
                    Text(studio.targetTime.map { StudioClock.time($0, precise: true) } ?? "—")
                        .font(.system(size: 27, weight: .medium, design: .rounded)).monospacedDigit()
                    if let t = studio.targetTime, t > studio.duration {
                        Text("Beyond the end of this clip").font(.caption).foregroundStyle(.secondary)
                    } else if studio.point == nil && studio.ready {
                        Text("Waiting for ball marks").font(.caption).foregroundStyle(.secondary)
                    } else if !studio.comparingModels, let p = studio.point, !(0...1).contains(p.x) || !(0...1).contains(p.y) {
                        Text("Forecast ends outside the frame").font(.caption).foregroundStyle(.secondary)
                    }
                }
                Button { studio.hold() } label: {
                    Label(studio.frozen == nil ? "Hold forecast" : "Resume live", systemImage: studio.frozen == nil ? "pin" : "arrow.clockwise")
                }.disabled(studio.point == nil)
                if let held = studio.frozen, let target = studio.targetTime {
                    VStack(alignment: .leading, spacing: 7) {
                        Text("Held at \(StudioClock.time(held.at, precise: true))").font(.caption)
                        if target - Studio.scoringTolerance <= studio.duration {
                            Button("Review scoring frame") { studio.reviewScoringFrame() }
                                .disabled(studio.isSeeking)
                                .help("Check the closest visible ball mark within 60 milliseconds of the target.")
                        }
                        if target <= studio.duration {
                            Button("View exact target") { studio.seek(target) }.disabled(studio.isSeeking)
                        }
                        Group {
                            if let mark = studio.scoringMark {
                                if studio.comparingModels {
                                    Text(String(format: "Scored mark at %.3f s", mark.time))
                                } else if let comparison = studio.comparison { Text(comparison) }
                            } else if studio.reviewedWithoutMark {
                                Text("No visible ball mark within 60 ms of the target.")
                            } else if !studio.isSeeking && studio.time >= target {
                                Text("No scored mark yet.")
                            }
                        }.font(.caption).foregroundStyle(.secondary)
                    }
                }
                Divider()
                VStack(alignment: .leading, spacing: 9) {
                    Text("Trails").font(.subheadline.weight(.medium))
                    Toggle("Observed ball", isOn: $studio.showObservations)
                    Toggle("Players · 3 s", isOn: Binding(get: { studio.showPlayers }, set: studio.setPlayers))
                    Text("Both trails start at the feet. The near player tends back toward their recent court position. The far player’s 3 s estimate stays at their last mark.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    if studio.clip?.track == nil, studio.clip != nil {
                        Toggle("Detect ball", isOn: Binding(get: { studio.trackingEnabled }, set: studio.setTracking))
                        if studio.scanning { ProgressView("Analyzing frames…").controlSize(.small).font(.caption) }
                        if let issue = studio.scanIssue { Text(issue).font(.caption).foregroundStyle(.secondary) }
                    }
                }.toggleStyle(.switch).controlSize(.small)
                if let clip = studio.clip {
                    Divider()
                    VStack(alignment: .leading, spacing: 5) {
                        Text(studio.observationsLabel).font(.caption)
                        Text("\(studio.history.filter(\.isVisible).count) visible ball marks in the input")
                            .font(.caption).monospacedDigit().foregroundStyle(.secondary)
                        if let track = clip.track {
                            if let url = track.sourceURL, ["http", "https"].contains(url.scheme?.lowercased() ?? "") {
                                Link(track.source, destination: url).font(.caption)
                            } else { Text(track.source).font(.caption).foregroundStyle(.secondary).textSelection(.enabled) }
                        }
                    }
                }
            }.frame(maxWidth: .infinity, alignment: .leading).padding(18)
        }
    }
}

// Every vertex is a timestamped mark or a real model output. Separate series break lines at gaps.
private struct HeightSample: Identifiable {
    let seconds: Double
    let height: Double
    let method: BallMethod?
    let segment: Int
    var name: String { method?.rawValue ?? "Observed" }
    var series: String { "\(name) \(segment)" }
    var id: String { "\(name) \(seconds)" }
    var symbol: BasicChartSymbolShape {
        switch method?.trailTip ?? .circle {
        case .circle: return .circle
        case .square: return .square
        case .triangle: return .triangle
        case .diamond: return .diamond
        }
    }
}

private struct BallHeightPlot: View {
    @ObservedObject var studio: Studio

    private var samples: [HeightSample] {
        guard !studio.isSeeking else { return [] }
        let cutoff = studio.frozen?.at ?? studio.issuedCutoff ?? studio.time
        var result = [HeightSample]()
        var segment = 0
        var lastTime: Double?
        for mark in studio.heightPlotMarks {
            guard mark.isVisible, let y = mark.y else { lastTime = nil; continue }
            if lastTime.map({ mark.time - $0 > 0.4 }) ?? true { segment += 1 }
            result.append(HeightSample(seconds: mark.time - cutoff, height: 100 * (1 - y),
                                       method: nil, segment: segment))
            lastTime = mark.time
        }
        for kind in studio.comparingModels ? studio.availableMethods : [studio.method] {
            let path = studio.comparingModels ? studio.path(for: kind) : studio.ballTrail
            var previousIndex: Int?
            for point in path {
                // Only issued horizons belong here. The overlay's zero-time anchor repeats an earlier mark.
                guard let index = Studio.leads.firstIndex(of: point.horizon), point.y.isFinite else { continue }
                if previousIndex.map({ index != $0 + 1 }) ?? true { segment += 1 }
                result.append(HeightSample(seconds: point.horizon, height: 100 * (1 - point.y),
                                           method: kind, segment: segment))
                previousIndex = index
            }
        }
        return result
    }

    var body: some View {
        let data = samples
        let lead = studio.lead
        let right = max(lead, data.last(where: { $0.method == nil })?.seconds ?? lead)
        // Keep the frame edges stable, and make room if a model predicts above or below the picture.
        let heights = data.map(\.height)
        let low = min(0, floor((heights.min() ?? 0) / 50) * 50)
        let high = max(100, ceil((heights.max() ?? 100) / 50) * 50)
        VStack(alignment: .leading, spacing: 5) {
            Text("Ball height in the picture").font(.subheadline.weight(.medium))
            Text("Percent up from the bottom").font(.caption).foregroundStyle(.secondary)
            Chart {
                RuleMark(x: .value("Forecast issued", 0))
                    .foregroundStyle(.white.opacity(0.65))
                    .lineStyle(StrokeStyle(lineWidth: 1))
                    .accessibilityLabel("Forecast issued at zero seconds")
                ForEach(data) { sample in
                    LineMark(x: .value("Seconds from forecast", sample.seconds),
                             y: .value("Height from bottom (%)", sample.height),
                             series: .value("Trace", sample.series))
                        .foregroundStyle(sample.method?.trailColor ?? .white)
                        .lineStyle(StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round))
                        .symbol(sample.symbol).symbolSize(sample.method == nil ? 11 : 18)
                        .accessibilityLabel(Text(sample.name))
                        .accessibilityValue(Text(String(format: "%+.2f seconds, %.1f percent up the picture",
                                                        sample.seconds, sample.height)))
                }
            }
            .chartLegend(.hidden)
            .chartXScale(domain: -1...right)
            .chartYScale(domain: low...high)
            .chartXAxis {
                AxisMarks(values: [-1.0, 0, lead]) { value in
                    AxisTick()
                    if let t = value.as(Double.self), t != 0 || lead > 0.2 {
                        AxisValueLabel(anchor: t < 0 ? .topLeading : (t > 0 ? .topTrailing : .top),
                                       collisionResolution: .disabled) {
                            Text(t > 0 ? "+\(StudioClock.lead(t))" : StudioClock.lead(t))
                        }
                    }
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: [low, (low + high) / 2, high]) { value in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                    AxisValueLabel()
                }
            }
            .frame(height: 100)
            .padding(7)
            .background(Color(white: 0.10), in: RoundedRectangle(cornerRadius: 6))
            .environment(\.colorScheme, .dark)
            .accessibilityLabel("Ball height by seconds from forecast")
            Text("Seconds from forecast time").font(.caption).foregroundStyle(.secondary)
            Group {
                if studio.isSeeking { Text("Seeking…") }
                else if data.isEmpty { Text("Waiting for visible ball marks.") }
                else if data.contains(where: { $0.method != nil }) {
                    Text("White dots are observed marks. Colored symbols are forecasts.")
                } else { Text("White dots are marks. Waiting for a forecast.") }
            }.font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

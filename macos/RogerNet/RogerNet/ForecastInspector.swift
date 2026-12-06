// Select a ball model, inspect its target, and compare a held forecast during playback.
import Charts
import SwiftUI

// Keep the caption, state and press action on the same native control. The SwiftUI
// switch on macOS can expose the caption as text next to an unnamed switch.
private final class InspectorCheckCell: NSButtonCell {
    override func accessibilityPerformPress() -> Bool {
        guard let button = controlView as? NSButton, button.isEnabled,
              button.target != nil, button.action != nil else { return false }
        let previous = button.state
        button.performClick(nil)
        return button.state != previous
    }
}

private final class InspectorCheckButton: NSButton {
    override class var cellClass: AnyClass? { get { InspectorCheckCell.self } set {} }
    override func accessibilityPerformPress() -> Bool { cell?.accessibilityPerformPress() ?? false }
}

private struct InspectorCheck: NSViewRepresentable {
    let title: String
    @Binding var isOn: Bool
    @Environment(\.isEnabled) private var isEnabled

    init(_ title: String, isOn: Binding<Bool>) {
        self.title = title
        _isOn = isOn
    }

    final class Coordinator: NSObject {
        var value: Binding<Bool>
        init(_ value: Binding<Bool>) { self.value = value }

        @objc func change(_ sender: NSButton) {
            value.wrappedValue = sender.state == .on
            sender.state = value.wrappedValue ? .on : .off
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator($isOn) }

    func makeNSView(context: Context) -> NSButton {
        let button = InspectorCheckButton(checkboxWithTitle: title, target: context.coordinator, action: #selector(Coordinator.change(_:)))
        button.setContentHuggingPriority(.required, for: .horizontal)
        return button
    }

    func updateNSView(_ button: NSButton, context: Context) {
        context.coordinator.value = $isOn
        if button.title != title { button.title = title }
        button.setAccessibilityLabel(title)
        button.cell?.setAccessibilityLabel(title)
        button.state = isOn ? .on : .off
        button.isEnabled = isEnabled
    }
}

// Keep the visible title and the accessibility press on one native button. A successful
// one-step action can remove that button before AppKit checks the resulting state.
private final class InspectorActionCell: NSButtonCell {
    override func accessibilityPerformPress() -> Bool {
        guard let button = controlView as? InspectorPushButton, button.isEnabled,
              button.target != nil, button.action != nil else { return false }
        let completed = button.completed
        if completed?() == true { return false }
        button.performClick(nil)
        return completed?() ?? true // A movie seek completes on a later decoded frame.
    }
}
private final class InspectorPushButton: NSButton {
    var completed: (() -> Bool)?
    override class var cellClass: AnyClass? { get { InspectorActionCell.self } set {} }
    override func accessibilityPerformPress() -> Bool { cell?.accessibilityPerformPress() ?? false }
}

private struct InspectorAction: NSViewRepresentable {
    let title: String
    let explanation: String
    var spokenTitle: String? = nil
    var completed: (() -> Bool)? = nil
    let perform: () -> Void
    @Environment(\.isEnabled) private var isEnabled

    @MainActor final class Coordinator: NSObject {
        var perform: () -> Void
        init(_ perform: @escaping () -> Void) { self.perform = perform }
        @objc func press(_ sender: NSButton) { perform() }
    }
    func makeCoordinator() -> Coordinator { Coordinator(perform) }
    func makeNSView(context: Context) -> NSButton {
        let button = InspectorPushButton(title: title, target: context.coordinator, action: #selector(Coordinator.press(_:)))
        button.bezelStyle = .rounded
        button.setContentHuggingPriority(.required, for: .horizontal)
        return button
    }
    func updateNSView(_ button: NSButton, context: Context) {
        context.coordinator.perform = perform
        (button as? InspectorPushButton)?.completed = completed
        button.title = title
        button.setAccessibilityLabel(spokenTitle ?? title)
        button.cell?.setAccessibilityLabel(spokenTitle ?? title)
        button.toolTip = explanation
        button.isEnabled = isEnabled
    }
}

// The on-screen menu and its VoiceOver interaction share the same AppKit control.
struct MenuChoice<Value: Hashable>: NSViewRepresentable {
    let title: String
    let values: [Value]
    @Binding var selection: Value
    var spokenLabel: ((Value) -> String)? = nil
    let label: (Value) -> String

    final class Coordinator: NSObject {
        var choice: MenuChoice
        init(_ choice: MenuChoice) { self.choice = choice }

        @objc func choose(_ sender: NSPopUpButton) {
            let index = sender.indexOfSelectedItem
            if choice.values.indices.contains(index) { choice.selection = choice.values[index] }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSPopUpButton {
        let popup = NSPopUpButton(frame: .zero, pullsDown: false)
        popup.controlSize = .regular
        popup.target = context.coordinator
        popup.action = #selector(Coordinator.choose(_:))
        popup.setContentHuggingPriority(.required, for: .horizontal)
        return popup
    }

    func updateNSView(_ popup: NSPopUpButton, context: Context) {
        context.coordinator.choice = self
        popup.setAccessibilityLabel(title)
        popup.cell?.setAccessibilityLabel(title)
        let labels = values.map(label)
        if popup.itemTitles != labels {
            popup.removeAllItems()
            popup.addItems(withTitles: labels)
            for (value, item) in zip(values, popup.itemArray) {
                item.setAccessibilityLabel(spokenLabel?(value) ?? label(value))
            }
            popup.invalidateIntrinsicContentSize()
        }
        if let index = values.firstIndex(of: selection), popup.indexOfSelectedItem != index {
            popup.selectItem(at: index)
        }
        popup.setAccessibilityValue(spokenLabel?(selection) ?? label(selection))
    }
}

struct ForecastInspector: View {
    @ObservedObject var studio: Studio
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 17) {
                Picker("Inspector", selection: $studio.inspectorSubject) {
                    ForEach(InspectorSubject.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).labelsHidden().accessibilityLabel("Forecast subject")
                if studio.clip != nil {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Forecast timing").font(.subheadline.weight(.medium))
                        MenuChoice(title: "Forecast timing", values: studio.availableForecastTimings,
                                   selection: Binding(get: { studio.forecastTiming }, set: studio.setForecastTiming)) { $0.rawValue }
                        if studio.forecastTiming == .automatic {
                            Text(studio.shotTimingExplanation).font(.caption)
                            if !studio.offersHitHints {
                                InspectorAction(title: "Use video motion hints", explanation: "Track the ball directly in the movie.", perform: { studio.enableMotionHints() }).fixedSize()
                            }
                        } else if studio.forecastTiming == .afterHit {
                            Text(studio.shotTimingExplanation).font(.caption)
                            if let hint = studio.visibleHitHint {
                                InspectorAction(title: "Review possible hit at " + StudioClock.time(hint.contact, precise: true),
                                                explanation: "Review a change in ball motion. This hint does not start a forecast.",
                                                perform: { studio.reviewHitHint() }).fixedSize()
                            } else if studio.offersHitHints {
                                Text("Motion hints use the ball’s speed and direction over recent frames. Confirm the strike yourself.")
                                    .font(.caption).foregroundStyle(.secondary)
                            } else if studio.canUseMotionHints {
                                InspectorAction(title: "Use video motion hints",
                                                explanation: "Track the ball in the movie to suggest racket contacts.",
                                                perform: { studio.enableMotionHints() }).fixedSize()
                                Text("Uses ball tracking from the video and turns off reviewed marks when needed.")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            InspectorAction(title: "Mark racket hit here", explanation: "Use the racket contact on the displayed frame.",
                                            perform: { studio.markRacketHit() }).fixedSize().disabled(!studio.canMarkRacketHit)
                            if studio.recentRacketHit(at: studio.time) != nil, !studio.isPlaying {
                                Button("Remove this hit") { studio.removeRacketHit() }.buttonStyle(.borderless)
                            }
                        }
                    }
                }
                if studio.inspectorSubject == .players, studio.isLaterBallFrame, !studio.isCombinedReview {
                    Text("Checking the ball only. A new player forecast here would start on a different frame.")
                    Button("Resume live") { studio.hold() }
                } else if studio.inspectorSubject == .ball, !studio.showsMovieBall {
                    Text("Checking players only. To check both together, start with matching three-second forecasts on the same frame.")
                    Button("Return to forecast start") { studio.returnToPose() }
                } else if studio.inspectorSubject == .players {
                    PlayerPoseInspector(studio: studio)
                } else {
                    ballInspector
                }
                if studio.hasReviewedMarks {
                    Divider()
                    InspectorCheck("Use reviewed marks", isOn: Binding(get: { studio.useReviewedMarks }, set: studio.setUseReviewedMarks))
                        .help("Use saved ball and foot observations. Stick figures always come from the video.")
                }
                if studio.scanning {
                    ProgressView(studio.finishedScans(at: studio.time) ? "Preparing later frames…" : "Analyzing this section…")
                        .controlSize(.small).font(.caption)
                }
                if let issue = studio.scanIssue { Text(issue).font(.caption).foregroundStyle(Color.primary) }
            }.frame(maxWidth: .infinity, alignment: .leading).padding(16)
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .foregroundStyle(colorScheme == .dark ? Color.white : Color.black)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Forecast inspector")
    }

    @ViewBuilder private var ballInspector: some View {
        VStack(alignment: .leading, spacing: 7) {
            if studio.availableMethods.count > 1 {
                InspectorCheck("Compare models", isOn: Binding(get: { studio.comparingModels }, set: studio.setComparison))
            }
            if studio.comparingModels {
                ForEach(studio.availableMethods, id: \.self) { kind in
                    HStack {
                        TrailSwatch(color: kind.trailColor, tip: kind.trailTip, role: kind == studio.method ? .selectedBall : .comparison)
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
                MenuChoice(title: "Ball model", values: studio.availableMethods,
                           selection: Binding(get: { studio.method }, set: studio.selectMethod)) { $0.rawValue }
            }
        }
        VStack(alignment: .leading, spacing: 7) {
            Text("Ball look-ahead").font(.body.weight(.semibold))
                .foregroundStyle(colorScheme == .dark ? Color.white : Color.black)
            MenuChoice(title: "Ball look-ahead", values: Studio.leads,
                       selection: Binding(get: { studio.lead }, set: { value in
                if studio.frozen != nil { studio.hold() }
                studio.lead = value
                studio.showForecastEndpoint = true
            })) { "\(StudioClock.lead($0)) s" }
        }
        if studio.clip != nil {
            Text(studio.ballViewExplanation).font(.caption).foregroundStyle(Color.primary)
            if studio.hasEarlyHalfPoint, studio.frozen == nil, !studio.showsTimedBallTrail || studio.lead != 0.5 {
                InspectorAction(title: "Show Half-Second Position", explanation: "Keep this frame and show the early ball forecast.",
                            completed: { studio.hasEarlyHalfPoint && studio.lead == 0.5 && studio.showsTimedBallTrail },
                            perform: { studio.showEarlyBallPosition() }).fixedSize()
            }
        }
        if !studio.showsTimedBallTrail {
            VStack(alignment: .leading, spacing: 3) {
                InspectorCheck("Possible rebound", isOn: $studio.showRebound)
                Text("A hard-court example. Spin and surface grip are unknown.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let flight = studio.flight(for: studio.method), flight.landing != nil, flight.remaining > 0 {
                DisclosureGroup("Bounce detail") {
                    BallBounceDetailView(flight: flight, sourceSize: studio.size, showRebound: studio.showRebound)
                }
            }
        }
        Divider()
        VStack(alignment: .leading, spacing: 6) {
            if studio.showsTimedBallTrail || studio.targetTime != nil {
                Text(studio.showsTimedBallTrail ? "Target time" : "Estimated bounce time").font(.caption).foregroundStyle(Color.primary)
                Text(studio.targetTime.map { StudioClock.time($0, precise: true) } ?? "—")
                    .font(.system(size: 27, weight: .medium, design: .rounded)).monospacedDigit()
            }
            if studio.showsTimedBallTrail, let t = studio.targetTime, t > studio.duration {
                Text("Beyond the end of this clip").font(.caption).foregroundStyle(Color.primary)
            } else if studio.missingBallForecastReason != nil || (studio.showsTimedBallTrail && studio.hasEarlyHalfPoint && studio.point == nil) {
                if let reason = studio.missingBallForecastReason { Text(reason).font(.caption).foregroundStyle(Color.primary) }
                if let next = studio.nextTrackableBallTime {
                    Button("Go to tracked ball at \(StudioClock.time(next, precise: true))") { studio.goToNextTrackableBall() }
                        .buttonStyle(.borderless)
                        .help("Seek to the next analyzed frame with enough recent ball positions for this forecast.")
                }
            } else if studio.showsTimedBallTrail, !studio.comparingModels, let p = studio.point, !(0...1).contains(p.x) || !(0...1).contains(p.y) {
                Text("Forecast ends outside the frame").font(.caption).foregroundStyle(Color.primary)
            }
        }
        Button { studio.hold() } label: {
            Label(studio.frozen == nil ? "Hold forecast" : "Resume live", systemImage: studio.frozen == nil ? "pin" : "arrow.clockwise")
        }.buttonStyle(.borderless).disabled(studio.point == nil)
        if studio.frozen == nil, studio.clip != nil, studio.showsTimedBallTrail {
            Button(studio.canCheckTogether ? "Check ball and players · 3 s" : "Check \(StudioClock.lead(studio.ballReviewLead))-second ball trail") { studio.checkBallTrail() }
                .buttonStyle(.borderless).disabled(!studio.canCheckBallTrail)
                .help("Keep this forecast and compare it with positions measured later in the movie.")
            if studio.canCheckTogether {
                Button("Check ball only") { studio.checkBallTrail(alsoCheckPose: false) }.buttonStyle(.borderless)
            }
        }
        if !studio.showsTimedBallTrail, studio.canCheckFirstBounce || studio.markingBounce || studio.bounceMeasurement != nil {
            if studio.markingBounce {
                Button("Cancel contact mark") { studio.cancelBounceMark() }.buttonStyle(.borderless)
            } else {
                InspectorAction(title: studio.bounceMeasurement == nil ? "Check first bounce…" : "Mark first bounce again…",
                                explanation: "Hold the prediction, step to the first ground contact, and mark it on the movie.",
                                completed: { studio.markingBounce }, perform: { studio.checkFirstBounce() })
                    .fixedSize().disabled(!studio.canCheckFirstBounce)
            }
            if let result = studio.bounceMeasurement {
                Text(result.summary).font(.callout).monospacedDigit()
                Text("Contact marked at " + StudioClock.time(result.stamp, precise: true) + ". On the marked frame, the oval is the estimate and the cross is your mark. Camera motion can affect the pixel distance.")
                    .font(.caption).foregroundStyle(Color.primary)
            }
        }
        if let held = studio.frozen, let target = studio.targetTime {
            VStack(alignment: .leading, spacing: 7) {
                Text("Held at \(StudioClock.time(held.at, precise: true))").font(.caption)
                if !studio.heldReviewSeconds.isEmpty {
                    Text("Inspect held trail").font(.subheadline.weight(.medium))
                    HStack(spacing: 5) {
                        ForEach(studio.heldReviewSeconds, id: \.self) { second in
                            InspectorAction(title: "+\(Int(second)) s", explanation: "Seek within the original held forecast.",
                                            spokenTitle: "Inspect held forecast at \(Int(second)) seconds",
                                            perform: { studio.viewHeldSecond(second) }).fixedSize()
                        }
                    }.controlSize(.small).disabled(studio.isSeeking)
                    if !studio.heldStrikes.isEmpty {
                        Text("Later racket contacts").font(.subheadline.weight(.medium))
                        ForEach(studio.heldStrikes) { strike in
                            InspectorAction(title: strike.title(since: held.at),
                                            explanation: "Go to this contact frame in the held forecast.",
                                            spokenTitle: strike.title(since: held.at) + " after forecast",
                                            perform: { studio.viewHeldStrike(strike) })
                                .fixedSize().controlSize(.small)
                        }
                    }
                    if let gap = studio.heldBallFrame {
                        Text(gap.summary).font(.callout.weight(.medium)).monospacedDigit()
                        Text(gap.source == .detector
                             ? "Ring = forecast. Cross = video detection. The tracker can miss."
                             : "Ring = forecast. Cross = ball mark on this frame.").font(.caption)
                    } else if studio.heldCursorElapsed != nil, studio.showObservations, !studio.isPlaying, !studio.comparingModels {
                        Text("No ball comparison on this frame.").font(.caption)
                    } else {
                        Text("The open ring shows the held forecast at the displayed frame.").font(.caption)
                    }
                }
                if studio.showsTimedBallTrail && target - Studio.scoringTolerance <= studio.duration {
                    Button("Review scoring frame") { studio.reviewScoringFrame() }
                        .disabled(studio.isSeeking)
                        .help("Jump to the closest visible human mark within 60 milliseconds of the target.")
                }
                if target <= studio.duration {
                    if studio.showsTimedBallTrail {
                        Button("View exact target") { studio.seek(target) }
                            .buttonStyle(.borderless).disabled(studio.isSeeking)
                            .help("Seek to the requested time, even when it falls between video frames.")
                    }
                    Button(studio.showsTimedBallTrail ? "First frame at or after target" : "View estimated bounce frame") {
                        studio.viewTargetFrame()
                    }.buttonStyle(.borderless).disabled(studio.isSeeking)
                }
                if studio.showsTimedBallTrail {
                    Group {
                        if let mark = studio.scoringMark, studio.comparingModels {
                            Text(String(format: "Scored mark at %.3f s", mark.time))
                        } else if let comparison = studio.comparison {
                            Text(comparison)
                        } else if studio.reviewedWithoutMark {
                            Text("No visible human mark within 60 ms of the target.")
                        } else if !studio.isSeeking && studio.time >= target {
                            Text("No scored mark yet.")
                        }
                    }.font(.caption)
                }
                if let review = studio.heldBallReview {
                    HeldBallDiagram(review: review, model: studio.method, source: held.observationSource)
                }
            }
        }
        Divider()
        VStack(alignment: .leading, spacing: 9) {
            Text("Trails").font(.subheadline.weight(.medium))
            InspectorCheck("Observed ball", isOn: $studio.showObservations)
            if studio.aligningCourt {
                Button("Cancel court alignment") { studio.cancelCourtAlignment() }.buttonStyle(.borderless)
            } else {
                Button(studio.courtAligned ? "Realign court…" : "Align court…") { studio.startCourtAlignment() }
                    .buttonStyle(.borderless).disabled(!studio.ready)
                if studio.courtAligned && !studio.isPlaying && !studio.isSeeking && !studio.marking && !studio.isCheckingPose {
                    InspectorCheck("Check court alignment", isOn: $studio.showCourtGuide)
                    if studio.showCourtGuide {
                        Text("The dashed lines outline the service boxes. The bracket marks the center net strap.")
                            .font(.caption).foregroundStyle(Color.primary)
                        if studio.courtFollowBusy {
                            HStack { ProgressView().controlSize(.small); Text("Matching court lines…") }
                            Button("Cancel") { studio.discardCourtProposal() }
                        } else if studio.proposedCourt != nil {
                            Button("Use this alignment") { studio.acceptCourtProposal() }
                            Button("Discard preview") { studio.discardCourtProposal() }
                        } else if studio.canFollowCourt {
                            Button("Follow court to this frame") { studio.followCourt() }
                                .help("Preview the service boxes in the current camera view.")
                        }
                        if let note = studio.courtFollowNote { Text(note).font(.caption) }
                    }
                }
            }
            if studio.usesRawBall {
                InspectorCheck("Detect ball", isOn: Binding(get: { studio.trackingEnabled }, set: studio.setTracking))
            }
        }.controlSize(.small)
        if let clip = studio.clip {
            Divider()
            VStack(alignment: .leading, spacing: 5) {
                Text(studio.observationsLabel).font(.caption)
                Text("\(studio.history.filter(\.isVisible).count) visible ball marks in the input")
                    .font(.caption).monospacedDigit().foregroundStyle(Color.primary)
                if let track = clip.track {
                    if let url = track.sourceURL, ["http", "https"].contains(url.scheme?.lowercased() ?? "") {
                        Link(track.source, destination: url).font(.caption)
                    } else { Text(track.source).font(.caption).foregroundStyle(Color.primary).textSelection(.enabled) }
                }
            }
            DisclosureGroup("Ball height chart", isExpanded: $studio.showBallHeight) {
                if studio.showBallHeight { BallHeightPlot(studio: studio) }
            }.font(.subheadline)
        }
    }
}

// This small plot stays in video coordinates. Measured dots remain separate through track losses.
struct HeldBallDiagram: View {
    let review: BallTrailReview
    let model: BallMethod
    let source: String

    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityDifferentiateWithoutColor) private var differentiate

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Where did the ball go?").font(.subheadline.weight(.semibold))
            Text("\(model.rawValue) forecast and later ball marks").font(.caption)
            Canvas { ctx, size in
                ctx.clip(to: Path(CGRect(origin: .zero, size: size)))
                func fit(_ p: CGPoint) -> CGPoint {
                    CGPoint(x: p.x / review.size.width * size.width, y: p.y / review.size.height * size.height)
                }
                let horizon = review.forecast.compactMap { $0.last?.time }.max() ?? 3
                let style = ForecastRibbon.Style(horizon: horizon, opaque: reduceTransparency,
                                                 patterned: differentiate, tip: model.trailTip, compact: true)
                for run in review.forecast {
                    let fitted = run.map { RibbonKnot(time: $0.time, point: fit($0.point)) }
                    // The frozen diagnostic already contains samples of the exact issued curve.
                    ForecastRibbon.draw(fitted, color: model.trailColor, style: style, in: ctx)
                    if let last = fitted.last { model.trailTip.draw(at: last.point, radius: 3.5, color: Color(cgColor: ForecastRibbon.timeInk(1)), in: ctx) }
                }
                for dot in review.observed {
                    ctx.fill(RibbonTip.circle.path(at: fit(dot.point), radius: 1.6), with: .color(.white))
                }
            }
            .aspectRatio(review.size.width / review.size.height, contentMode: .fit)
            .background(Color(white: 0.12), in: RoundedRectangle(cornerRadius: 4))
            .accessibilityHidden(true)
            Text("Forecast time · purple at the start, yellow at the end\nWhite dots · later marks").font(.caption)
            if let mean = review.meanDistance {
                Text("Mean gap \(mean, specifier: "%.0f") px across \(review.distances.count) marks.")
                    .font(.caption).monospacedDigit()
            } else {
                Text(review.observed.isEmpty ? "No later ball marks yet." : "No marks coincide with a forecast segment.")
                    .font(.caption)
            }
            Text(source == "Ball tracked from video" ? "Compared with video detections. The tracker can miss the ball." : source)
                .font(.caption).foregroundStyle(Color.primary)
        }
        .accessibilityElement(children: .combine)
    }
}

private struct PlayerPoseInspector: View {
    @ObservedObject var studio: Studio

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Toggle("Stick figures", isOn: Binding(get: { studio.showPlayerPoses }, set: studio.setPlayerPoses))
                .toggleStyle(.checkbox)
                .accessibilityLabel("Stick figures")
            if studio.showPlayerPoses && studio.hasPoseModel {
                Text("Figures on court").font(.subheadline.weight(.medium))
                Picker("Figures on court", selection: $studio.figureMode) {
                    ForEach(PlayerFigureMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.pickerStyle(.segmented).labelsHidden().disabled(studio.isCheckingPose)
            }
            InspectorCheck("Foot trails · 3 s", isOn: Binding(get: { studio.showPlayers }, set: studio.setPlayers))
                .disabled(studio.isCheckingPose)
        }.controlSize(.small)
        if studio.showPlayerPoses {
            Divider()
            if studio.hasPoseModel {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Pose Transformer").font(.headline)
                    Picker("Look ahead", selection: $studio.poseLead) {
                        ForEach(PlayerPoseTransformer.horizons, id: \.self) { value in
                            Text("+\(StudioClock.lead(value)) s").tag(value)
                        }
                    }.pickerStyle(.segmented).labelsHidden().disabled(studio.isCheckingPose)
                    let now = studio.isCheckingPose ? studio.checkedVideoPose : studio.playerPoseFrame(at: studio.time)
                    let predicted = studio.predictedPose
                    if let predicted {
                        Text("Forecast issued at \(StudioClock.time(predicted.t - studio.poseLead, precise: true))")
                            .font(.caption).monospacedDigit()
                    }
                    PoseComparisonGrid(current: now, predicted: predicted,
                                       aspect: studio.size.width / studio.size.height,
                                       lead: studio.poseLead)
                    if studio.isCheckingPose, let predicted {
                        if let now {
                            Text("Largest misses on court").font(.caption.weight(.semibold))
                            Text("The white line joins the detected dot to the forecast ring.")
                                .font(.caption).foregroundStyle(Color.primary)
                            forSide("Near", predicted.nearPose, now.nearPose)
                            forSide("Far", predicted.farPose, now.farPose)
                        }
                        Button("Return to forecast start") { studio.returnToPose() }
                    } else if let predicted {
                        Button(studio.canCheckTogether ? "Check ball and players · 3 s" : "Check players only") { studio.checkPose() }
                            .disabled(!studio.canCheckPose)
                            .help("Keep the predicted joints and advance the movie to their target.")
                        if studio.canCheckTogether {
                            Button("Check players only") { studio.checkPose(alsoCheckBall: false) }
                                .buttonStyle(.borderless)
                        }
                        if !studio.canCheckPose {
                            Text("Target \(StudioClock.time(predicted.t, precise: true)) falls after this clip.")
                                .font(.caption).foregroundStyle(Color.primary)
                        }
                    } else {
                        Text("Waiting for a trackable sequence of player joints.")
                            .font(.caption).foregroundStyle(Color.primary)
                    }
                }.buttonStyle(.borderless)
            } else {
                Text("Solid figures follow the joints visible in the video.").font(.callout)
                Button("Open player pose model…") { studio.importModel(playerPose: true) }.buttonStyle(.borderless)
            }
            if let issue = studio.poseIssue { Text(issue).font(.caption).foregroundStyle(Color.primary) }
        }
    }

    private func forSide(_ side: String, _ predicted: PlayerPose?, _ observed: PlayerPose?) -> some View {
        let errors = PoseDrawing.jointMisses(predicted, observed, size: studio.size)
        return VStack(alignment: .leading, spacing: 2) {
            if let largest = errors.max(by: { $0.distance < $1.distance }) {
                let mean = errors.map(\.distance).reduce(0, +) / Double(errors.count)
                Text("\(side) · \(mean, specifier: "%.0f") px mean · \(errors.count) joints")
                Text("Largest miss at \(jointLabel(largest.joint)) · \(largest.distance, specifier: "%.0f") px")
                    .foregroundStyle(Color.primary)
            } else {
                Text("\(side) · No shared joints")
            }
        }.font(.caption).monospacedDigit()
    }

    private func jointLabel(_ joint: PlayerPose.Joint) -> String {
        if joint == .root { return "hip center" }
        return joint.rawValue.replacingOccurrences(of: "([A-Z])", with: " $1",
                                                    options: .regularExpression).lowercased()
    }
}

// The camera-view inset magnifies only the part of this physical flight around impact.
private struct BallBounceDetailView: View {
    let flight: CourtFlight
    let sourceSize: CGSize
    let showRebound: Bool
    @Environment(\.accessibilityReduceTransparency) private var opaque
    @Environment(\.accessibilityDifferentiateWithoutColor) private var patterned

    var body: some View {
        let before = min(0.12, flight.remaining)
        let after = showRebound ? (flight.reboundSamples.last?.lead ?? flight.remaining) - flight.remaining : 0
        let timing = String(format: "Square −%.0f ms  ·  Oval contact", before*1000) +
            (after > 0 ? String(format: "  ·  Circle +%.0f ms", after*1000) : "")
        VStack(alignment: .leading, spacing: 5) {
            Text("Magnified camera view").font(.caption).foregroundStyle(.secondary)
            Canvas { ctx, size in
                guard let detail = BallBounceDetail(flight, showRebound: showRebound, sourceSize: sourceSize, viewSize: size),
                      let first = detail.incoming.first else { return }
                let style = ForecastRibbon.Style(horizon: detail.contactLead, opaque: opaque, patterned: patterned, compact: true)
                ForecastRibbon.draw(detail.incoming, color: .white, style: style, in: ctx)
                let endInk = Color(cgColor: ForecastRibbon.timeInk(1))
                if let contact = detail.outgoing.first, let end = detail.outgoing.last {
                    var path = Path()
                    path.move(to: contact.point)
                    for p in detail.outgoing.dropFirst() { path.addLine(to: p.point) }
                    ctx.stroke(path, with: .color(endInk),
                               style: StrokeStyle(lineWidth: BallDisplayFlight.reboundWidth, lineCap: .round, lineJoin: .round,
                                                  dash: BallDisplayFlight.dashes))
                    RibbonTip.circle.draw(at: end.point, radius: 3, color: endInk, in: ctx)
                }
                RibbonTip.square.draw(at: first.point, radius: 3, color: .white, in: ctx)
                let oval = Path(ellipseIn: CGRect(x: detail.ground.x-6, y: detail.ground.y-3, width: 12, height: 6))
                ctx.stroke(oval, with: .color(.black), lineWidth: 3.5)
                ctx.stroke(oval, with: .color(endInk), lineWidth: 1.8)
            }.frame(height: BallBounceDetail.panelHeight)
                .background(Color(white: 0.10), in: RoundedRectangle(cornerRadius: 6))
                .accessibilityHidden(true)
            Text(timing).font(.caption).fixedSize(horizontal: false, vertical: true)
        }.accessibilityElement(children: .combine)
    }
}

// Every vertex is a timestamped mark or a real model output. Separate series break lines at gaps.
private struct HeightSample: Identifiable {
    let seconds: Double
    let height: Double
    let method: BallMethod?
    let segment: Int
    var showDot = true
    var rebound = false
    var name: String { (method?.rawValue ?? "Observed") + (rebound ? " possible rebound" : "") }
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
        let source: BallDisplayTrail.Source = studio.usesRawBall && studio.trackingEnabled
            ? .detector(frameInterval: studio.frameDuration) : .reviewed
        for mark in studio.heightPlotMarks {
            guard mark.isVisible, let y = mark.y else { lastTime = nil; continue }
            if lastTime.map({ mark.time - $0 > source.maximumGap + 1e-9 || studio.beginsNewBallTrack(after: $0, at: mark.time) }) ?? true {
                segment += 1
            }
            result.append(HeightSample(seconds: mark.time - cutoff, height: 100 * (1 - y),
                                       method: nil, segment: segment))
            lastTime = mark.time
        }
        for kind in studio.comparingModels ? studio.availableMethods : [studio.method] {
            let path = studio.comparingModels ? studio.path(for: kind) : studio.ballTrail
            if studio.showsTimedBallTrail {
                let knots = path.map { RibbonKnot(time: $0.horizon, point: CGPoint(x: $0.x, y: $0.y)) }
                for run in ForecastRibbon.runs(knots, schedule: [0] + BallForecaster.forecastHorizons) {
                    segment += 1
                    for knot in run {
                        result.append(HeightSample(seconds: knot.time, height: 100 * (1 - knot.point.y),
                                                   method: kind, segment: segment))
                    }
                }
                continue
            }
            if let flight = studio.flight(for: kind), flight.remaining > 0 {
                segment += 1
                let curves = BallDisplayFlight(flight, showRebound: studio.showRebound)
                for sample in curves.incoming {
                    result.append(HeightSample(seconds: sample.time, height: 100 * (1 - sample.point.y),
                                               method: kind, segment: segment, showDot: false))
                }
                segment += 1
                for sample in curves.outgoing {
                    result.append(HeightSample(seconds: sample.time, height: 100 * (1 - sample.point.y),
                                               method: kind, segment: segment, showDot: false, rebound: true))
                }
            }
        }
        return result
    }

    var body: some View {
        let data = samples
        let flightEnd = data.filter { $0.method != nil }.map(\.seconds).max()
        let lead = studio.showsTimedBallTrail ? studio.lead : max(0.2, flightEnd ?? studio.lead)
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
                        .lineStyle(StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round,
                                               dash: sample.method == nil ? [] : (sample.rebound ? [1.5, 3] : [4, 3])))
                    if sample.showDot {
                        PointMark(x: .value("Seconds from forecast", sample.seconds),
                                  y: .value("Height from bottom (%)", sample.height))
                            .foregroundStyle(sample.method?.trailColor ?? .white)
                            .symbol(sample.symbol).symbolSize(sample.method == nil ? 11 : 23)
                            .accessibilityLabel(Text(sample.name))
                            .accessibilityValue(Text(String(format: "%+.2f seconds, %.1f percent up the picture",
                                                            sample.seconds, sample.height)))
                    }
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
                            Text(t > 0 && !studio.showsTimedBallTrail ? String(format: "+%.2f", t) :
                                 (t > 0 ? "+\(StudioClock.lead(t))" : StudioClock.lead(t)))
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
                    Text(studio.showsTimedBallTrail ? "White dots are observed marks. Colored symbols are forecasts." :
                            "White dots are observed marks. The dashed curve follows the estimated ball center.")
                } else { Text("White dots are marks. Waiting for a forecast.") }
            }.font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

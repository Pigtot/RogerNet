// Native match library, video workspace, and keyboard commands for RogerNet.
import AVFoundation
import SwiftUI

@MainActor
final class ClipThumbnail: ObservableObject {
    @Published var image: NSImage?
}

struct ClipRow: View {
    let clip: Clip
    @StateObject private var thumbnail = ClipThumbnail()

    var body: some View {
        HStack(spacing: 9) {
            ZStack {
                RoundedRectangle(cornerRadius: 5).fill(.secondary.opacity(0.16))
                if let thumbnail = thumbnail.image {
                    Image(nsImage: thumbnail).resizable().scaledToFill()
                } else { Image(systemName: "film").foregroundStyle(.secondary) }
            }.frame(width: 54, height: 36).clipShape(RoundedRectangle(cornerRadius: 5))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(clip.title).font(.subheadline.weight(.medium)).lineLimit(2)
                if let track = clip.track {
                    Text(StudioClock.time(track.duration) + " · " + String(track.height) + "p")
                        .font(.caption2).foregroundStyle(.secondary).monospacedDigit()
                }
            }
        }.padding(.vertical, 4).accessibilityElement(children: .combine)
        .task(id: clip.id) {
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: clip.url))
            generator.maximumSize = CGSize(width: 200, height: 115)
            generator.appliesPreferredTrackTransform = true
            if let result = try? await generator.image(at: CMTime(seconds: clip.track?.startTime ?? 0, preferredTimescale: 600)) {
                thumbnail.image = NSImage(cgImage: result.image, size: .zero)
            }
        }
    }
}

private struct TrailKey: View {
    let text: String
    let color: Color
    let tip: RibbonTip?
    var role: ForecastRibbon.Role = .selectedBall
    var body: some View {
        HStack(spacing: 4) {
            TrailSwatch(color: color, tip: tip, role: role)
            Text(text)
        }
    }
}

// Use the native radio group's own name and actions. The hosting view does not need a separate focusable label.
struct BallViewPicker: View {
    @ObservedObject var studio: Studio
    var body: some View {
        BallViewSegments(selection: Binding(get: { studio.ballView }, set: studio.setBallView),
                         nextTitle: "Next " + StudioClock.lead(studio.lead) + " s")
            .fixedSize()
            .disabled(!studio.canChangeBallView)
    }
}

private struct BallViewSegments: NSViewRepresentable {
    @Binding var selection: BallView
    let nextTitle: String
    @Environment(\.isEnabled) private var enabled
    private let explanation = "This shot follows the ball toward its first bounce. The time view shows the model’s successive ball positions across the rally."

    final class Coordinator: NSObject {
        var binding: Binding<BallView>
        init(_ binding: Binding<BallView>) { self.binding = binding }
        @objc func changed(_ sender: NSSegmentedControl) {
            guard sender.isEnabled, (0..<2).contains(sender.selectedSegment) else { return }
            binding.wrappedValue = sender.selectedSegment == 0 ? .shot : .rally
            sender.selectedSegment = binding.wrappedValue == .shot ? 0 : 1
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator($selection) }
    func makeNSView(context: Context) -> NSSegmentedControl {
        let control = NSSegmentedControl(labels: ["This shot", nextTitle], trackingMode: .selectOne,
                                         target: context.coordinator, action: #selector(Coordinator.changed(_:)))
        control.controlSize = .regular
        control.segmentStyle = .rounded
        control.setContentHuggingPriority(.required, for: .horizontal)
        // AppKit exposes the cell as AXRadioGroup. The control view itself is ignored.
        control.cell?.setAccessibilityLabel("Ball view")
        control.setAccessibilityLabel("Ball view")
        control.setAccessibilityHelp(explanation)
        control.toolTip = explanation
        return control
    }
    func updateNSView(_ control: NSSegmentedControl, context: Context) {
        context.coordinator.binding = $selection
        if control.label(forSegment: 1) != nextTitle {
            control.setLabel(nextTitle, forSegment: 1)
            control.invalidateIntrinsicContentSize()
        }
        control.selectedSegment = selection == .shot ? 0 : 1
        control.isEnabled = enabled
    }
}

struct StudioView: View {
    @ObservedObject var studio: Studio

    var body: some View {
        NavigationSplitView {
            List(selection: Binding(get: { studio.clip?.id }, set: { url in
                if let next = studio.clips.first(where: { $0.id == url }), studio.clip?.id != next.id { studio.select(next) }
            })) {
                ForEach(["Match library", "Imported"], id: \.self) { group in
                    let matches = studio.clips.filter { clip in
                        clip.origin == group && (studio.query.isEmpty || clip.title.localizedCaseInsensitiveContains(studio.query) ||
                            clip.track?.subtitle?.localizedCaseInsensitiveContains(studio.query) == true)
                    }
                    if !matches.isEmpty {
                        Section {
                            ForEach(matches) { clip in
                                ClipRow(clip: clip).tag(clip.id).contextMenu {
                                    if clip.origin == "Imported" {
                                        Button("Remove from Library") { studio.forget(clip) }
                                    }
                                }
                            }
                        } header: {
                            Text(group).accessibilityHeading(.h2)
                        }
                    }
                }
            }
            .searchable(text: $studio.query, placement: .sidebar, prompt: "Find a match")
            .accessibilityLabel("Movie library")
            .navigationSplitViewColumnWidth(min: 175, ideal: 220, max: 300)
            .navigationTitle("RogerNet")
        } detail: {
            Group {
                VStack(alignment: .leading, spacing: 16) {
                    if let clip = studio.clip {
                        PlayerView(studio: studio)
                        if studio.showsMovieBall {
                            HStack(spacing: 12) {
                                BallViewPicker(studio: studio)
                                if !studio.showInspector || studio.inspectorSubject == .players {
                                    Text(studio.ballViewExplanation)
                                        .font(.caption)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                        HStack(spacing: 14) {
                            if studio.isCheckingPose {
                                Label("Detected joint", systemImage: "circle.fill")
                                Label("Forecast joint", systemImage: "circle")
                            }
                            if studio.showsMovieBall && studio.showObservations {
                                TrailKey(text: studio.usesRawBall ? "Tracked ball" : "Reviewed ball", color: trackedBallColor, tip: nil)
                            }
                            if studio.showsMovieBall, !studio.comparingModels, studio.showsTimedBallTrail, !studio.ballTrail.isEmpty {
                                if studio.hasEarlyHalfPoint {
                                    Label("Ball at +0.5 s", systemImage: "square")
                                } else {
                                    TrailKey(text: "Now → +\(StudioClock.lead(studio.lead)) s", color: studio.method.trailColor, tip: studio.method.trailTip)
                                }
                            } else if !studio.showsTimedBallTrail, !studio.isCheckingPose, !studio.comparingModels, let flight = studio.flight(for: studio.method) {
                                TrailKey(text: flight.landing == nil ? "Short flight" : "First bounce", color: studio.method.trailColor, tip: .circle)
                            }
                            if !studio.isCheckingPose && !studio.isLaterBallFrame && (studio.showPlayers || studio.showPlayerPoses) {
                                TrailKey(text: "Near player", color: PlayerTrailColor.near, tip: .circle, role: .player)
                                TrailKey(text: "Far player", color: PlayerTrailColor.far, tip: .diamond, role: .player)
                            }
                            Spacer()
                            if studio.frozen != nil { Label("Held", systemImage: "pin.fill") }
                        }.font(.callout.weight(.medium)).foregroundStyle(Color.primary)
                        if let review = studio.reviewDescription {
                            Text(review).font(.caption).fixedSize(horizontal: false, vertical: true)
                        }
                        if studio.showsMovieBall && studio.comparingModels && (!studio.showInspector || studio.inspectorSubject == .players) {
                            HStack(spacing: 14) {
                                ForEach(studio.availableMethods, id: \.self) { kind in
                                    TrailKey(text: kind.rawValue, color: kind.trailColor, tip: kind.trailTip, role: kind == studio.method ? .selectedBall : .comparison)
                                }
                            }.font(.caption).foregroundStyle(Color.primary)
                        }
                        Transport(studio: studio)
                        if studio.placingPoint {
                            Text("Enter percentages from the left and top (0–100). Press ⌘ Return to place the point, or click the video.")
                                .font(.caption)
                        }
                        if studio.aligningCourt {
                            Text([studio.courtAlignmentIssue, studio.courtAlignmentPrompt].compactMap { $0 }.joined(separator: " "))
                                .font(.callout).foregroundStyle(Color.primary)
                        } else if studio.markingBounce {
                            Text("Step to the first bounce. Place the point where the ball touches the court.")
                                .font(.callout)
                        } else if studio.marking {
                            HStack {
                                Text(studio.pointStatus ?? "Place the ball, then advance to the next frame.")
                                Spacer()
                                Button("Advance 0.2 s") { studio.step(0.2) }
                            }.font(.caption)
                        } else if let message = studio.pointStatus {
                            Text(message).font(.caption)
                        } else if clip.track == nil {
                            Text("Choose Mark Ball Positions to add a mark.")
                                .font(.caption).foregroundStyle(Color.primary)
                        }
                    } else {
                        VStack(spacing: 14) {
                            Image(systemName: "play.rectangle").font(.largeTitle).accessibilityHidden(true)
                            Text("Open a tennis movie").font(.title2.weight(.semibold))
                            Button("Open Movie…") { studio.importFiles() }
                        }
                        .foregroundStyle(Color(nsColor: .labelColor))
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                    .padding(17)
                    .background(Color(nsColor: .windowBackgroundColor))
                    .accessibilityElement(children: .contain)
                    .accessibilityLabel("Match workspace")
            }
            .inspector(isPresented: Binding(get: { studio.showInspector && studio.clip != nil },
                                            set: { if studio.clip != nil { studio.showInspector = $0 } })) {
                ForecastInspector(studio: studio)
                    .inspectorColumnWidth(min: 195, ideal: 225, max: 310)
            }
            .navigationTitle(studio.clip?.title ?? "RogerNet")
            .navigationSubtitle(studio.clip?.track?.subtitle ?? "")
            .toolbarBackground(Color(nsColor: .windowBackgroundColor), for: .windowToolbar)
            .toolbarBackground(.visible, for: .windowToolbar)
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button { studio.importFiles() } label: { Label("Open Movie", systemImage: "folder") }
                        .help("Open a movie and its optional ball track")
                    Button { studio.showInspector.toggle() } label: { Label("Forecast Inspector", systemImage: "sidebar.right") }
                        .help("Show or hide forecast inspector")
                        .disabled(studio.clip == nil)
                }
            }
        }
        .onOpenURL { studio.open(urls: [$0]) }
        .dropDestination(for: URL.self) { urls, _ in
            let media = urls.filter { ["mp4", "mov", "m4v", "json"].contains($0.pathExtension.lowercased()) }
            guard !media.isEmpty else { return false }
            studio.open(urls: media)
            return true
        }
        .alert("RogerNet", isPresented: Binding(get: { studio.error != nil }, set: { if !$0 { studio.error = nil } })) {
            Button("OK") { studio.error = nil }
        } message: { Text(studio.error ?? "") }
    }
}

private final class GuidePresentation: ObservableObject {
    @Published var isPresented = false
}

// Both destinations are public and open in the user's browser only when selected.
private enum StudioHelp {
    static let privacy = URL(string: "https://github.com/Pigtot/RogerNet/blob/main/macos/RogerNet/Privacy.md")!
    static let support = URL(string: "https://github.com/Pigtot/RogerNet/blob/main/macos/RogerNet/store/support.md")!
}

#if !ROGERNET_UI_BENCHMARK
@main
#endif
struct RogerNetApp: App {
    @StateObject private var studio = Studio(rememberWorkspace: true)
    @StateObject private var guide = GuidePresentation()
    var body: some Scene {
        Window("RogerNet", id: "studio") {
            StudioView(studio: studio).frame(minWidth: 840, minHeight: 530)
                .sheet(isPresented: $guide.isPresented) { MatchGuide() }
        }
        .defaultSize(width: 1190, height: 730)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Movie…") { studio.importFiles() }.keyboardShortcut("o")
                Button("Open Match Library…") { studio.importFiles(folder: true) }
                    .keyboardShortcut("o", modifiers: [.command, .shift])
                Button("Save Ball Track…") { studio.saveTrack() }.keyboardShortcut("s")
                    .disabled(!studio.canSave)
                Button("Open Ball Model…") { studio.importModel() }
                Button("Open Player Pose Model…") { studio.importModel(playerPose: true) }
            }
            SidebarCommands()
            CommandGroup(replacing: .help) {
                Button("RogerNet Help") { guide.isPresented = true }.keyboardShortcut("?")
                Divider()
                Link("Privacy Policy", destination: StudioHelp.privacy)
                Link("Contact Support", destination: StudioHelp.support)
            }
            CommandGroup(after: .sidebar) {
                Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                    .keyboardShortcut("i", modifiers: [.control, .command])
            }
            CommandMenu("Playback") {
                Button(studio.marking ? "Stop Marking Ball Positions" : "Mark Ball Positions") { studio.toggleMarking() }
                    .keyboardShortcut("m", modifiers: [.command, .shift]).disabled(!studio.ready || !studio.canMarkBall)
                Button(studio.aligningCourt ? "Cancel Court Alignment" : "Align Court") {
                    if studio.aligningCourt { studio.cancelCourtAlignment() } else { studio.startCourtAlignment() }
                }.keyboardShortcut("l", modifiers: [.command, .shift]).disabled(!studio.ready)
                Button("Follow Court to This Frame") { studio.previewCameraChange() }
                    .disabled(!studio.canPreviewCameraChange || studio.courtFollowBusy)
                Divider()
                if studio.hasShotDemo {
                    Button("Show Shot Demo") { studio.openShotDemo() }
                    Button("Show First Bounce") { studio.openShotDemo(firstBounce: true) }
                }
                if studio.hasEarlyBallDemo {
                    Button("Show Half-Second Demo") { studio.openEarlyBallDemo() }
                }
                Button(studio.isPlaying ? "Pause" : "Play") { studio.togglePlayback() }
                    .keyboardShortcut(.space, modifiers: [])
                Button("Back One Second") { studio.step(-1) }.keyboardShortcut(.leftArrow, modifiers: [])
                Button("Forward One Second") { studio.step(1) }.keyboardShortcut(.rightArrow, modifiers: [])
                Button("Advance 0.2 Seconds") { studio.step(0.2) }.keyboardShortcut(.rightArrow, modifiers: [.option])
                Button("Previous Frame") { studio.stepFrame(-1) }.keyboardShortcut(",", modifiers: [])
                Button("Next Frame") { studio.stepFrame(1) }.keyboardShortcut(".", modifiers: [])
                Divider()
                Toggle("Compare Ball Models", isOn: Binding(get: { studio.comparingModels }, set: studio.setComparison))
                    .keyboardShortcut("k", modifiers: [.command, .shift]).disabled(studio.availableMethods.count < 2)
                Button(studio.frozen == nil ? "Hold Forecast" : "Resume Live Forecasts") { studio.hold() }
                    .keyboardShortcut("h", modifiers: [.shift, .command]).disabled(studio.point == nil)
            }
        }
    }
}

private struct MatchGuide: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Watching a rally").font(.title2.bold())
            Text("Open a movie or choose a point in the library. Space plays or pauses. The arrow keys move one second. The comma and period keys move one video frame.")
            Text("Choose This shot to see where the ball might land. On an aligned court, an oval marks the estimated first bounce. Choose Next 3 s to see where the model expects the ball as the rally continues. The wide band changes from purple through teal to yellow as time advances. A return during those seconds can change the direction. The near player’s feet have a cyan trail and the far player’s have a coral trail.")
            Text("In Playback, choose Mark Ball Positions or Align Court. Tab between X and Y, enter percentages from the left and top, then press Command-Return. You can also click the video. For alignment, use a steady frame and place the four service-line corners in the order shown. After a pan, pause and choose Follow Court to This Frame in Playback. Check the service boxes against the paint before accepting the preview.")
            Text("Open Players to inspect both stick figures. Video shows detected joints using solid lines. Forecast shows dashed limbs when a pose model is installed. When both three-second forecasts start together, choose Check ball and players to see the original trail and figures on the later frame. You can also check each separately.")
            Text("For a timed trail, choose Hold forecast, then Review scoring frame to see the closest human mark within 60 milliseconds and the error in pixels. View exact target goes to the target time. Automatically tracked dots are estimates. Camera movement can shift the scene under a held forecast.")
            Text("Turn on Compare models to see three ball trails from the same frame. Hold them and view the target to see how far each prediction missed.")
            Text("Turn off Use reviewed marks to track a library match from its video alone. A ring surrounds a fresh ball detection. Forecasts resume once the same moving object has been tracked for several frames.")
            Divider()
            Text("Privacy").font(.headline)
            Text("RogerNet processes video on this Mac. Your library keeps access to the files you open. Control-click an imported movie and choose Remove from Library to forget it. The original movie stays in Finder.")
            HStack {
                Link("Privacy Policy", destination: StudioHelp.privacy)
                Link("Contact Support", destination: StudioHelp.support)
            }
            DisclosureGroup("Model and footage credits") {
                ScrollView {
                    Text(credits).font(.caption).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }.frame(height: 125)
            }
            HStack { Spacer(); Button("Done") { dismiss() }.keyboardShortcut(.defaultAction) }
        }.padding(26).frame(width: 475)
    }

    private var credits: String {
        let files = [
            Bundle.main.url(forResource: "ThirdPartyNotices", withExtension: "txt"),
            Bundle.main.url(forResource: "PlayerPoseModel-LICENSE", withExtension: "txt"),
            Bundle.main.url(forResource: "FOOTAGE-LICENSES", withExtension: "txt", subdirectory: "MatchSample")
        ]
        let notices = files.compactMap { $0 }.compactMap { try? String(contentsOf: $0, encoding: .utf8) }
        return notices.joined(separator: "\n\n")
    }
}

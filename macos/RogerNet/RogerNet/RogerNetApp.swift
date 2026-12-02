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
            VStack(alignment: .leading, spacing: 3) {
                Text(clip.title).font(.subheadline.weight(.medium)).lineLimit(2)
                if let track = clip.track {
                    Text(StudioClock.time(track.duration) + " · " + String(track.height) + "p")
                        .font(.caption2).foregroundStyle(.secondary).monospacedDigit()
                }
            }
        }.padding(.vertical, 4)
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
    var body: some View {
        HStack(spacing: 4) {
            TrailSwatch(color: color, tip: tip)
            Text(text)
        }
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
                        Section(group) {
                            ForEach(matches) { clip in
                                ClipRow(clip: clip).tag(clip.id).contextMenu {
                                    if clip.origin == "Imported" {
                                        Button("Remove from Library") { studio.forget(clip) }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            .searchable(text: $studio.query, placement: .sidebar, prompt: "Find a match")
            .navigationSplitViewColumnWidth(min: 175, ideal: 220, max: 300)
            .navigationTitle("RogerNet")
        } detail: {
            Group {
                VStack(alignment: .leading, spacing: 16) {
                    if let clip = studio.clip {
                        PlayerView(studio: studio)
                        HStack(spacing: 14) {
                            if studio.showObservations {
                                TrailKey(text: "Observed", color: BallMethod.transformer.trailColor, tip: nil)
                            }
                            if !studio.comparingModels {
                                TrailKey(text: studio.method.rawValue, color: studio.method.trailColor, tip: studio.method.trailTip)
                            }
                            if studio.showPlayers {
                                TrailKey(text: "Near", color: PlayerTrailColor.near, tip: .circle)
                                TrailKey(text: "Far", color: PlayerTrailColor.far, tip: .diamond)
                            }
                            Spacer()
                            if studio.frozen != nil { Label("Held", systemImage: "pin.fill") }
                        }.font(.caption).foregroundStyle(.secondary)
                        if studio.comparingModels && !studio.showInspector {
                            HStack(spacing: 14) {
                                ForEach(studio.availableMethods, id: \.self) { kind in
                                    TrailKey(text: kind.rawValue, color: kind.trailColor, tip: kind.trailTip)
                                }
                            }.font(.caption).foregroundStyle(.secondary)
                        }
                        Transport(studio: studio)
                        if studio.marking {
                            HStack {
                                Text("Click the ball, advance, then mark it again.")
                                Spacer()
                                Button("Advance 0.2 s") { studio.step(0.2) }
                            }.font(.caption)
                        } else if clip.track == nil {
                            Text("Pause and click the pen to add a ball mark.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    } else {
                        ContentUnavailableView {
                            Label("Open a tennis movie", systemImage: "play.rectangle")
                        } actions: { Button("Open Movie…") { studio.importFiles() } }
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                    .padding(17)
                    .background(Color(nsColor: .windowBackgroundColor))
            }
            .inspector(isPresented: $studio.showInspector) {
                ForecastInspector(studio: studio)
                    .inspectorColumnWidth(min: 195, ideal: 225, max: 310)
            }
            .navigationTitle(studio.clip?.title ?? "RogerNet")
            .navigationSubtitle(studio.clip?.track?.subtitle ?? "")
            .toolbar {
                ToolbarItemGroup(placement: .primaryAction) {
                    Button { studio.importFiles() } label: { Label("Open Movie", systemImage: "folder") }
                        .help("Open a movie and its optional ball track")
                    Button { studio.showInspector.toggle() } label: { Label("Forecast Inspector", systemImage: "sidebar.right") }
                        .help("Show or hide forecast inspector")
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
                Button("Open Forecast Model…") { studio.importModel() }
            }
            SidebarCommands()
            CommandGroup(replacing: .help) {
                Button("RogerNet Help") { guide.isPresented = true }.keyboardShortcut("?")
            }
            CommandGroup(after: .sidebar) {
                Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                    .keyboardShortcut("i", modifiers: [.control, .command])
            }
            CommandMenu("Playback") {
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
                Divider()
                BodyForecastMenuItem()
            }
        }
        Window("Body Forecast", id: "body-forecast") {
            BodyForecastView(studio: studio)
        }
        .defaultSize(width: 780, height: 440)
    }
}

private struct MatchGuide: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Watching a rally").font(.title2.bold())
            Text("Open a movie or choose a point in the library. Space plays or pauses. The arrow keys move one second. The comma and period keys move one video frame.")
            Text("Choose a ball model and a look-ahead in the inspector. Solid marks show the ball’s recent positions. A translucent trail connects the predicted positions. Its outlined tip marks the selected look-ahead. Cyan follows the near player and coral follows the far player.")
            Text("Choose Hold forecast, then Review scoring frame to jump to the closest visible ball mark within 60 milliseconds of the target. The court shows the scored mark. The inspector gives its time and the distance each forecast missed, in image pixels. View exact target takes you to the requested time.")
            Text("Turn on Compare models to see all three ball forecasts from the same frame.")
            Divider()
            Text("Privacy").font(.headline)
            Text("RogerNet processes video on this Mac. Your library keeps access to the files you open. Control-click an imported movie and choose Remove from Library to forget it. The original movie stays in Finder.")
            Link("Read the full privacy policy", destination: URL(string: "https://github.com/Pigtot/RogerNet/blob/main/macos/RogerNet/Privacy.md")!)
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
            Bundle.main.url(forResource: "FOOTAGE-LICENSES", withExtension: "txt", subdirectory: "MatchSample")
        ]
        let notices = files.compactMap { $0 }.compactMap { try? String(contentsOf: $0, encoding: .utf8) }
        return notices.joined(separator: "\n\n")
    }
}

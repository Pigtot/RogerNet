// Exercise the review fixture and archived models without opening or activating any window.
import AppKit
import Foundation

@main @MainActor enum CheckReviewReplay {
    static func wait(_ studio: Studio, _ label: String, until ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(25))
        while !ready() {
            if let issue = studio.error { throw StudioError(issue) }
            guard ContinuousClock.now < deadline else { throw StudioError("Timed out at " + label) }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count == 3 else { throw StudioError("Pass the archived app and the review movie.") }
        NSApplication.shared.setActivationPolicy(.prohibited)
        let movie = URL(fileURLWithPath: args[2])
        let stem = movie.deletingPathExtension()
        let studio = Studio(resources: URL(fileURLWithPath: args[1]).appendingPathComponent("Contents/Resources"),
                            rememberWorkspace: false)
        let methods: [BallMethod] = [.transformer, .gru, .pinn]
        guard studio.clips.isEmpty, studio.usesSpecialist, studio.hasPoseModel,
              studio.availableMethods == methods else { throw StudioError("Invalid public model set or library.") }
        studio.open(urls: [movie, stem.appendingPathExtension("roger.json"), stem.appendingPathExtension("players.json")])
        try await wait(studio, "import") { studio.ready && !studio.isSeeking }
        studio.setUseReviewedMarks(true)
        studio.setComparison(true)
        for lead in [0.5, 1.0] {
            // Both forecasts are scored at the same reviewed frame. The fixture has no
            // visible ball label close enough to 4.50 s to score a forecast there.
            let cutoff = 5.0 - lead
            if studio.frozen != nil { studio.hold() }
            studio.lead = lead
            studio.seek(cutoff)
            try await wait(studio, "issuing forecast") {
                abs(studio.time - cutoff) < 0.001 && !studio.isSeeking && studio.pausedFrame != nil &&
                methods.allSatisfy { studio.path(for: $0).last?.horizon == lead }
            }
            studio.hold()
            guard studio.targetTime == 5, studio.targetMark == nil else { throw StudioError("Incorrect forecast cutoff.") }
            studio.viewTargetFrame()
            try await wait(studio, "scoring forecast") { !studio.isSeeking && studio.targetMark != nil }
            for method in methods {
                guard let end = studio.path(for: method).last, let distance = studio.miss(of: end), distance.isFinite
                else { throw StudioError("No scored endpoint for " + method.rawValue) }
                print(String(format: "%.1f s %@ %.3f px", lead, method.rawValue, distance))
            }
        }
    }
}

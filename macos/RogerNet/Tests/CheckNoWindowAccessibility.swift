// Check native inspector and transport controls in process, without attaching them to a window.
import AppKit
import SwiftUI

@main @MainActor enum CheckNoWindowAccessibility {
    static func require(_ yes: Bool, _ message: String) throws {
        if !yes { throw StudioError(message) }
    }

    static func wait(_ message: String, until ready: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(8))
        while !ready() {
            try require(ContinuousClock.now < deadline, message)
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    static func descendants<T: NSView>(_ view: NSView, _ type: T.Type) -> [T] {
        guard !view.isHiddenOrHasHiddenAncestor else { return [] }
        return [view as? T].compactMap { $0 } + view.subviews.flatMap { descendants($0, type) }
    }

    struct PressResult: Encodable {
        let control: String
        let stateAfterPress: [Bool]
        let apiReturned: [Bool]
    }

    struct MenuResult: Encodable {
        let control: String
        let verifiedChoices: [String]
        let unignoredElementLabel: String
        let unignoredElementTitle: String
    }

    struct Run: Encodable {
        let scheme: String
        let checkboxes: [PressResult]
        let menus: [MenuResult]
        let hostWasNeverAttached: Bool
        let processInactiveAtCheckpoints: Bool
    }

    static func run() async throws -> Run {
        let args = CommandLine.arguments
        try require(args.count == 4 && ["light", "dark"].contains(args[3]),
                    "Pass the archived Resources folder, the fixture movie and light or dark.")
        let app = NSApplication.shared
        _ = app.setActivationPolicy(.prohibited)
        let scheme: ColorScheme = args[3] == "dark" ? .dark : .light
        let studio = Studio(resources: URL(fileURLWithPath: args[1]), rememberWorkspace: false)
        // Neither component presents an alert or an import panel. The app's scene is never launched.
        let host = NSHostingView(rootView: VStack {
            Transport(studio: studio)
            ForecastInspector(studio: studio)
        }.environment(\.colorScheme, scheme))
        host.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
        host.frame = NSRect(x: 0, y: 0, width: 950, height: 1800)
        func checkIsolation() throws {
            try require(host.window == nil && !app.isActive && !app.windows.contains(where: { $0.isVisible }),
                        "An accessibility check unexpectedly acquired a window or activated the process.")
        }
        try checkIsolation()
        let movie = URL(fileURLWithPath: args[2])
        studio.open(urls: [movie, movie.deletingPathExtension().appendingPathExtension("roger.json")])
        try await wait("Movie or reviewed marks unavailable.") { studio.ready && studio.hasReviewedMarks }
        studio.setUseReviewedMarks(false)

        func checkbox(_ title: String, value: () -> Bool) async throws -> PressResult {
            func element() -> NSAccessibilityProtocol? {
                host.layoutSubtreeIfNeeded()
                let items = descendants(host, NSButton.self).compactMap { button -> NSAccessibilityProtocol? in
                    guard let item = NSAccessibility.unignoredDescendant(of: button) as? NSAccessibilityProtocol,
                          item.accessibilityRole() == .checkBox, item.isAccessibilityEnabled(),
                          item.accessibilityLabel() == title || item.accessibilityTitle() == title else { return nil }
                    return item
                }
                return items.count == 1 ? items[0] : nil
            }
            try await wait("Expected one enabled checkbox named \(title).") { element() != nil }
            let initial = value()
            var returns: [Bool] = [], states: [Bool] = []
            for expected in [!initial, initial] {
                try checkIsolation()
                guard let item = element(),
                      (item.accessibilityValue() as? NSNumber)?.boolValue == !expected else {
                    throw StudioError("Unexpected initial value for \(title).")
                }
                // Record the method return separately. Never send a second press as a retry.
                returns.append(item.accessibilityPerformPress())
                try await wait("Press did not update both the app and the readable value for \(title).") {
                    value() == expected && (element()?.accessibilityValue() as? NSNumber)?.boolValue == expected
                }
                states.append(value())
            }
            return PressResult(control: title, stateAfterPress: states, apiReturned: returns)
        }

        func menu(_ title: String, choices: [String], modelIndex: () -> Int?) async throws -> MenuResult {
            func popup() -> NSPopUpButton? {
                host.layoutSubtreeIfNeeded()
                let items = descendants(host, NSPopUpButton.self).filter { $0.accessibilityLabel() == title && $0.isEnabled }
                return items.count == 1 ? items[0] : nil
            }
            func spokenValue(_ p: NSPopUpButton) -> String? {
                guard let element = NSAccessibility.unignoredDescendant(of: p) as? NSAccessibilityProtocol,
                      element.accessibilityRole() == .popUpButton
                else { return nil }
                return element.accessibilityValue() as? String
            }
            try await wait("Expected one enabled menu named \(title).") { popup() != nil }
            guard let first = popup(), let initial = modelIndex(), choices.indices.contains(initial),
                  let firstElement = NSAccessibility.unignoredDescendant(of: first) as? NSAccessibilityProtocol,
                  first.indexOfSelectedItem == initial, spokenValue(first) == choices[initial],
                  first.itemArray.map({ $0.accessibilityLabel() }) == choices.map(Optional.some)
            else { throw StudioError("Menu names or initial selection mismatch for \(title).") }
            // Dispatch the native action directly. Opening a menu would require a window.
            let indices = (1...choices.count).map { (initial + $0) % choices.count }
            for i in indices {
                try checkIsolation()
                guard let p = popup(), let action = p.action, p.target != nil else {
                    throw StudioError("Missing target/action for \(title).")
                }
                p.selectItem(at: i)
                try require(p.sendAction(action, to: p.target), "Undelivered menu action for \(title).")
                try await wait("Wrong selection or app state for \(title), option \(choices[i]).") {
                    guard let p = popup() else { return false }
                    return p.indexOfSelectedItem == i && p.selectedItem?.accessibilityLabel() == choices[i]
                        && spokenValue(p) == choices[i] && modelIndex() == i
                }
            }
            // A name on the view need not reach the unignored accessibility element.
            // Preserve missing names as findings even when every selection succeeds.
            return MenuResult(control: title, verifiedChoices: indices.map { choices[$0] },
                              unignoredElementLabel: firstElement.accessibilityLabel() ?? "",
                              unignoredElementTitle: firstElement.accessibilityTitle() ?? "")
        }

        studio.setComparison(false)
        let speeds: [Float] = [0.25, 0.5, 1, 2]
        let models: [BallMethod] = [.transformer, .gru, .pinn]
        let leads: [Double] = [0.2, 0.5, 1, 2, 3, 4, 5]
        var menus: [MenuResult] = []
        menus.append(try await menu("Playback speed", choices: ["Quarter speed", "Half speed", "Normal speed", "Double speed"]) {
            speeds.firstIndex(of: studio.rate)
        })
        menus.append(try await menu("Ball model", choices: ["Transformer", "GRU", "PINN"]) {
            models.firstIndex(of: studio.method)
        })
        menus.append(try await menu("Ball look-ahead", choices: ["0.2 s", "0.5 s", "1 s", "2 s", "3 s", "4 s", "5 s"]) {
            leads.firstIndex(of: studio.lead)
        })
        var checks: [PressResult] = []
        studio.lead = 0.5
        checks.append(try await checkbox("Compare models") { studio.comparingModels })
        checks.append(try await checkbox("Target marker") { studio.showForecastEndpoint })
        studio.lead = 3
        checks.append(try await checkbox("Forecast position trail") { studio.showForecastEndpoint })
        checks.append(try await checkbox("Observed ball") { studio.showObservations })
        checks.append(try await checkbox("Detect ball") { studio.trackingEnabled })
        checks.append(try await checkbox("Use reviewed marks") { studio.useReviewedMarks })
        studio.inspectorSubject = .players
        checks.append(try await checkbox("Foot trails · 3 s") { studio.showPlayers })
        try checkIsolation()
        return Run(scheme: args[3], checkboxes: checks, menus: menus, hostWasNeverAttached: host.window == nil,
                   processInactiveAtCheckpoints: !app.isActive)
    }

    static func main() async {
        do {
            let output = try await run()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            FileHandle.standardOutput.write(try encoder.encode(output))
            FileHandle.standardOutput.write(Data([10]))
        } catch {
            FileHandle.standardError.write(Data("Accessibility check failed. \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}

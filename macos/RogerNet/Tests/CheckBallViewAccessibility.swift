// Exercise the current production Ball view picker in a full, unattached StudioView. No window or scene is created.
import AppKit
import SwiftUI

@main @MainActor enum CheckBallViewAccessibility {
    struct Choice: Codable { let name, role: String; let selected, enabled: Bool }
    struct Readout: Codable {
        let label, title, titleElement: String?
        let role: String
        let selectedIndex: Int
        let choices: [Choice]
    }
    struct Press: Codable {
        let name: String, reportedSuccess: Bool
        let nativeSelectionChanged, bindingChanged: Bool
        let after: Readout
    }
    struct Report: Codable {
        let appearance: String
        let activationProhibitedRequestAccepted: Bool, activationPolicyRawValue: Int
        let hostStayedUnattached, processStayedInactive: Bool
        let reboundCheckboxPresses: Int
        let before: Readout, presses: [Press], compareMode: Readout
    }

    static func require(_ yes:Bool, _ failure:String) throws {
        if !yes { throw StudioError(failure) }
    }
    static func inspect(_ group:NSAccessibilityProtocol, _ p:NSSegmentedControl) -> Readout {
        let label = group.accessibilityTitleUIElement() as? NSAccessibilityProtocol
        let link = label?.accessibilityLabel() ?? label?.accessibilityTitle() ?? (label?.accessibilityValue() as? String)
        return Readout(label: group.accessibilityLabel(), title:group.accessibilityTitle(), titleElement:link,
                       role:group.accessibilityRole()?.rawValue ?? "", selectedIndex:p.selectedSegment,choices:children(group).map { e in
            Choice(name:e.accessibilityLabel() ?? e.accessibilityTitle() ?? "",
                   role:e.accessibilityRole()?.rawValue ?? "", selected:(e.accessibilityValue() as? NSNumber)?.boolValue ?? false,
                   enabled:e.isAccessibilityEnabled())
        })
    }
    static func children(_ e:NSAccessibilityProtocol) -> [NSAccessibilityProtocol] {
        (e.accessibilityChildren() ?? []).compactMap { $0 as? NSAccessibilityProtocol }
    }
    static func run() async throws -> Report {
        let a = CommandLine.arguments
        try require(a.count == 4 && ["light","dark"].contains(a[3]),"Pass model Resources, a reviewed fixture movie, and light or dark.")
        let app = NSApplication.shared
        let requested = app.setActivationPolicy(.prohibited)
        let policy = app.activationPolicy().rawValue
        // Sandboxed headless AppKit can report -1 (no process activation registration).
        // Abort for either regular or accessory activation. Never create, show, hide or focus a window.
        try require((app.activationPolicy() == .prohibited || policy == -1) && !app.isActive,"Expected an inactive process with activation prohibited or unavailable.")
        let s = Studio(resources:URL(fileURLWithPath:a[1]),rememberWorkspace:false)
        let movie = URL(fileURLWithPath:a[2])
        s.open(urls:[movie,movie.deletingPathExtension().appendingPathExtension("roger.json")])
        let scheme:ColorScheme = a[3] == "dark" ? .dark : .light
        let host = NSHostingView(rootView:StudioView(studio:s).environment(\.colorScheme,scheme))
        host.appearance = NSAppearance(named:scheme == .dark ? .darkAqua : .aqua)
        host.frame = CGRect(x:0,y:0,width:1280,height:800)
        func checkIsolation() throws {
            try require(host.window == nil && !app.isActive && !app.windows.contains(where:{$0.isVisible}),"Unexpected window or activation.")
        }
        func wait(_ label:String,_ ready:()->Bool) async throws {
            let until = ContinuousClock.now.advanced(by:.seconds(4))
            while true {
                try checkIsolation()
                host.layoutSubtreeIfNeeded()
                if ready() { return }
                try require(ContinuousClock.now < until,label)
                try await Task.sleep(for:.milliseconds(20))
            }
        }
        func segment(_ names:[String]) -> (NSSegmentedControl,NSAccessibilityProtocol)? {
            func find(_ v:NSView) -> [NSSegmentedControl] {
                guard !v.isHiddenOrHasHiddenAncestor else { return [] }
                var ans = v.subviews.flatMap(find)
                if let p=v as? NSSegmentedControl, p.segmentCount == 2,
                   (0..<2).map({ p.label(forSegment:$0) ?? "" }) == names { ans.append(p) }
                return ans
            }
            let p = find(host)
            guard p.count == 1, let g = NSAccessibility.unignoredDescendant(of:p[0]) as? NSAccessibilityProtocol else { return nil }
            return (p[0],g)
        }
        func reboundButton(in view: NSView) -> NSButton? {
            guard !view.isHiddenOrHasHiddenAncestor else { return nil }
            if let button = view as? NSButton, button.title == "Possible rebound" { return button }
            return view.subviews.lazy.compactMap { reboundButton(in: $0) }.first
        }
        var posts: [Press] = [], reboundPresses = 0
        var initial: Readout?
        for l in [0.5,3.0] {
            s.lead = l
            let names = ["This shot","Next "+StudioClock.lead(l)+" s"]
            try await wait("The real grouped control did not materialize at this horizon.") { segment(names) != nil }
            for (id,mode) in [(0,BallView.shot),(1,BallView.rally)] {
                guard let (p,g)=segment(names) else { throw StudioError("Missing segmented control.") }
                let original = inspect(g,p)
                if initial == nil { initial=original }
                try require(original.role == "AXRadioGroup" && original.label == "Ball view","The actual radio group must expose its name.")
                try require(original.choices.map(\.name) == names && original.choices.allSatisfy{$0.role == "AXRadioButton" && $0.enabled},"Accessible options must be named, enabled radio buttons.")
                try require(original.selectedIndex != id && !original.choices[id].selected && s.ballView != mode,"Press must start in the opposite mode.")
                let acknowledged = children(g)[id].accessibilityPerformPress()
                try await wait("Single native accessibility press failed to change the selected value and Ball view.") {
                    guard let (p,g)=segment(names) else { return false }
                    let r = inspect(g,p)
                    return r.selectedIndex == id && r.choices.map(\.selected) == (id == 0 ? [true,false] : [false,true]) && s.ballView == mode
                }
                let (pp,gg)=segment(names)!
                let after=inspect(gg,pp)
                posts.append(Press(name:names[id],reportedSuccess:acknowledged,nativeSelectionChanged:after.selectedIndex != original.selectedIndex,
                                   bindingChanged:s.ballView == mode,after:after))
                if mode == .shot {
                    try await wait("A shot should expose the optional rebound checkbox.") {
                        reboundButton(in: host)?.accessibilityLabel() == "Possible rebound" && s.showRebound
                    }
                    for value in [false,true] {
                        guard let button=reboundButton(in:host),
                              let control=NSAccessibility.unignoredDescendant(of:button) as? NSAccessibilityProtocol else { throw StudioError("Missing rebound checkbox.") }
                        _ = control.accessibilityPerformPress()
                        try await wait("One press should change the visible and stored rebound setting.") {
                            s.showRebound == value && (reboundButton(in:host)?.state == .on) == value
                        }
                        reboundPresses += 1
                    }
                } else {
                    try await wait("Rebound checkbox should exist only for This shot.") { reboundButton(in:host) == nil }
                }
            }
        }
        s.setComparison(true)
        let names = ["This shot","Next 3 s"]
        try await wait("Comparison should leave the time view selected and disable both options.") {
            guard let (p,g)=segment(names) else { return false }
            let r=inspect(g,p)
            return r.label == "Ball view" && r.role == "AXRadioGroup" && s.comparingModels && s.ballView == .rally && r.selectedIndex == 1 && r.choices.count == 2 && r.choices.allSatisfy{!$0.enabled}
        }
        let (p,g)=segment(names)!
        try checkIsolation()
        return Report(appearance:a[3],activationProhibitedRequestAccepted:requested,activationPolicyRawValue:policy,
                      hostStayedUnattached:host.window == nil,processStayedInactive:!app.isActive,reboundCheckboxPresses:reboundPresses,
                      before:initial!,presses:posts,compareMode:inspect(g,p))
    }
    static func main() async {
        do {
            let result=try await run(), e=JSONEncoder()
            e.outputFormatting=[.prettyPrinted,.sortedKeys]
            FileHandle.standardOutput.write(try e.encode(result))
            FileHandle.standardOutput.write(Data([10]))
        } catch {
            FileHandle.standardError.write(Data(("Ball view check failed. "+error.localizedDescription+"\n").utf8))
            exit(1)
        }
    }
}

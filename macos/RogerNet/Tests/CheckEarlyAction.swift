// Press the early-position button on an unattached native inspector in both system appearances.
import AppKit
import SwiftUI

@main @MainActor enum CheckEarlyAction {
    static func wait(_ message: String, _ done: () -> Bool) async throws {
        let deadline=ContinuousClock.now.advanced(by:.seconds(35))
        while !done() {
            if ContinuousClock.now>deadline {throw StudioError(message)}
            try await Task.sleep(for:.milliseconds(25))
        }
    }
    static func action(_ root: NSView) -> NSAccessibilityProtocol? {
        root.layoutSubtreeIfNeeded()
        var found: NSAccessibilityProtocol?, visited=Set<ObjectIdentifier>()
        func walk(_ obj: AnyObject, _ depth: Int) {
            guard found == nil, depth<40, visited.insert(ObjectIdentifier(obj)).inserted else {return}
            if let view=obj as? NSView,view.isHiddenOrHasHiddenAncestor {return}
            if let a=obj as? NSAccessibilityProtocol {
                if a.accessibilityRole() == .button && (a.accessibilityLabel()=="Show Half-Second Position" || a.accessibilityTitle()=="Show Half-Second Position") {found=a;return}
                for item in a.accessibilityChildren() ?? [] {walk(item as AnyObject,depth+1)}
            }
            if let v=obj as? NSView {
                if let e=NSAccessibility.unignoredDescendant(of:v) {walk(e as AnyObject,depth+1)}
                for c in v.subviews {walk(c,depth+1)}
            }
        }
        walk(root,0)
        return found
    }
    static func run() async throws {
        guard CommandLine.arguments.count==2 else {throw StudioError("Pass the local app bundle.")}
        let app=NSApplication.shared
        app.setActivationPolicy(.prohibited)
        let res=URL(fileURLWithPath:CommandLine.arguments[1]).appendingPathComponent("Contents/Resources")
        var reports=[[String:Any]]()
        for scheme:ColorScheme in [.light,.dark] {
            let s=Studio(resources:res,rememberWorkspace:false)
            s.openEarlyBallDemo()
            try await wait("The example did not issue.") {s.ready && !s.isSeeking && s.finishedScans(at:s.time) && s.hasEarlyHalfPoint}
            let t=s.time
            s.lead=3
            let host=NSHostingView(rootView:ForecastInspector(studio:s).environment(\.colorScheme,scheme))
            host.appearance=NSAppearance(named:scheme == .dark ? .darkAqua:.aqua)
            host.frame=NSRect(x:0,y:0,width:360,height:1500)
            try await wait("No named early-position action in the native inspector.") {action(host) != nil}
            guard let button=action(host),button.isAccessibilityEnabled() else { throw StudioError("Early action disabled.") }
            let success=button.accessibilityPerformPress()
            try await wait("One press did not show the early position on the same frame.") {
                s.time==t && s.lead==0.5 && s.showsTimedBallTrail && s.point?.horizon==0.5 && action(host)==nil
            }
            guard success else { throw StudioError("The accessibility API did not acknowledge the successful action.") }
            guard host.window==nil && !app.isActive && !app.windows.contains(where:{$0.isVisible}) else {throw StudioError("A visible window was opened.")}
            reports.append(["appearance":scheme == .dark ? "dark":"light","api_returned":success,"selection_changed":true,
                            "issue_time_preserved":true,"button_hidden_after_selection":true,"visible_windows":0])
        }
        try FileHandle.standardOutput.write(contentsOf:JSONSerialization.data(withJSONObject:reports,options:[.prettyPrinted,.sortedKeys]))
    }
    static func main() async {
        do {try await run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(1)}
    }
}

// Activate the real native timing menu in both inspector tabs without opening a window.
import AppKit
import SwiftUI

@main @MainActor enum CheckHitTimingControl {
    static func main() async throws {
        NSApplication.shared.setActivationPolicy(.prohibited)
        let a=CommandLine.arguments
        let res=URL(fileURLWithPath:a[1]).appendingPathComponent("Contents/Resources")
        let s=Studio(resources:res,rememberWorkspace:false)
        func wait(_ phase:String,_ f:()->Bool) async throws {
            let limit=ContinuousClock.now.advanced(by:.seconds(12))
            while !f() {if ContinuousClock.now>limit{throw StudioError("Timeout "+phase)};try await Task.sleep(for:.milliseconds(20))}
        }
        s.openShotDemo();try await wait("movie"){s.ready && !s.isSeeking && s.clip != nil}
        var checked=0
        for scheme in [ColorScheme.light,.dark] {
            for tab in [InspectorSubject.ball,.players] {
                s.inspectorSubject=tab;s.setForecastTiming(.continuous);s.setUseReviewedMarks(true);s.setTracking(false)
                let inspector=NSHostingView(rootView: ForecastInspector(studio:s).environment(\.colorScheme,scheme))
                inspector.frame=NSRect(x:0,y:0,width:350,height:1400)
                func find(_ v:NSView)->NSPopUpButton? {
                    if let b=v as? NSPopUpButton,b.accessibilityLabel()=="Forecast timing" {return b}
                    for child in v.subviews {if let c=find(child){return c}}
                    return nil
                }
                try await wait("timing menu on "+tab.rawValue){inspector.layoutSubtreeIfNeeded();return find(inspector) != nil}
                guard let popup=find(inspector),popup.itemTitles==["Continuous","After a detected hit","After a marked hit"],let action=popup.action else {throw StudioError("Missing timing choices.")}
                popup.selectItem(withTitle:"After a detected hit");popup.sendAction(action,to:popup.target)
                try await wait("automatic selection"){inspector.layoutSubtreeIfNeeded();return s.forecastTiming == .automatic && s.offersHitHints && popup.accessibilityValue() as? String == "After a detected hit"}
                guard !s.useReviewedMarks && s.racketHits.isEmpty else {throw StudioError("Automatic mode trusted reviewed marks.")}
                popup.selectItem(withTitle:"After a marked hit");popup.sendAction(action,to:popup.target)
                try await wait("manual selection"){s.forecastTiming == .afterHit && s.points.isEmpty}
                checked+=1
            }
        }
        guard checked==4 && !NSApp.windows.contains(where:{$0.isVisible}) else {throw StudioError("Incomplete native menu tests.")}
        print("Four native timing menus passed in both inspector tabs and appearances, including accessible selection and manual fallback.")
    }
}

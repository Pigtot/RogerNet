// Drive the paused camera alignment on a bare real movie and exercise its issue-time boundary.
import AppKit
import Foundation

@main @MainActor enum CheckCourtFollow {
  struct Catalog: Decodable { let movies: [String: CourtCorners] }
  static func wait(_ reason: String, _ condition: () -> Bool) async throws {
    let deadline = ContinuousClock.now.advanced(by: .seconds(50))
    while !condition() {
      if ContinuousClock.now >= deadline { throw StudioError(reason) }
      try await Task.sleep(for: .milliseconds(20))
    }
  }
  static func require(_ condition: Bool, _ reason: String) throws {
    if !condition { throw StudioError(reason) }
  }
  static func main() async throws {
    NSApplication.shared.setActivationPolicy(.prohibited)
    let args = CommandLine.arguments
    guard args.count == 4 else {
      throw StudioError("Pass app resources, the Viña movie and its initial court.")
    }
    let studio = Studio(resources: URL(fileURLWithPath: args[1]), rememberWorkspace: false)
    let movie = URL(fileURLWithPath: args[2])
    let catalog = try JSONDecoder().decode(
      Catalog.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
    guard let base = catalog.movies["vina"] else {
      throw StudioError("Missing first-frame calibration")
    }
    studio.select(Clip(url: movie, track: nil, origin: "Imported"), openingAt: 0)
    try await wait("Movie did not open at frame zero.") {
      studio.ready && !studio.isSeeking && studio.time == 0
    }
    studio.setTracking(false)
    studio.setPlayers(false)
    studio.setPlayerPoses(false)
    studio.startCourtAlignment()
    for p in base.corners { studio.alignCourt(x: p.x, y: p.y) }
    let initial = studio.courtLayout(at: 0)
    try require(initial?.corners == base.corners, "Failed to enter original calibration.")
    // Just inside the time interval actually occupied by source frame 80.
    let target = 2.672
    studio.seek(target)
    try await wait("Seek did not finish.") { !studio.isSeeking && abs(studio.time - target) < 1e-5 }
    studio.showCourtGuide = false
    studio.showInspector = false
    studio.inspectorSubject = .players
    try require(studio.canPreviewCameraChange && !studio.canFollowCourt, "The Playback command was unavailable with the inspector closed.")
    studio.previewCameraChange()
    try require(studio.showInspector && studio.inspectorSubject == .ball && studio.showCourtGuide,
                "The command did not expose the Ball inspector and court preview.")
    try await wait("Alignment stalled.") { !studio.courtFollowBusy }
    guard let proposed = studio.proposedCourt, let guide = studio.visibleCourtGuide else {
      throw StudioError(studio.courtFollowNote ?? "No preview")
    }
    let goal = CGPoint(x: 172, y: 1018)
    let near = proposed.corners[2]
    let cornerMiss = hypot(near.x * 1920 - goal.x, near.y * 1080 - goal.y)
    try require(
      cornerMiss < 25 && guide.lines.count == 5 && studio.courtLayout(at: target) == initial,
      "Preview changed the solver or missed the painted line.")
    studio.discardCourtProposal()
    try require(
      studio.courtLayout(at: target) == initial && studio.proposedCourt == nil,
      "Discard committed geometry.")
    studio.followCourt()
    studio.seek(2.5)
    try await wait("Stale seek did not finish.") {
      !studio.isSeeking && abs(studio.time - 2.5) < 1e-5
    }
    try require(
      studio.proposedCourt == nil && !studio.courtFollowBusy,
      "Another frame inherited an in-flight request.")
    studio.seek(target)
    try await wait("Could not restore target.") {
      !studio.isSeeking && abs(studio.time - target) < 1e-5
    }
    studio.followCourt()
    try await wait("Retry stalled.") { !studio.courtFollowBusy }
    guard studio.proposedCourt != nil else { throw StudioError("No second proposal.") }
    studio.acceptCourtProposal()
    let issued = studio.time
    try require(
      studio.courtLayout(at: issued)?.corners == proposed.corners
        && studio.courtLayout(at: issued - 0.001) == initial && !studio.canFollowCourt,
      "Incorrect issue-time boundary.")
    studio.seek(0)
    try await wait("Rewind stalled.") { !studio.isSeeking && studio.time == 0 }
    try require(
      studio.courtLayout(at: 0) == initial && studio.proposedCourt == nil && !studio.canFollowCourt,
      "Future alignment leaked into earlier frame.")
    try require(
      !NSApplication.shared.windows.contains(where: { $0.isVisible }), "Opened a visible window.")
    print(
      "Preview, discard, cancellation, commit and rewind passed. Frame 80 near-left miss \(cornerMiss) px."
    )
  }
}

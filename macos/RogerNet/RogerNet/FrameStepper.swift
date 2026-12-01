// Navigate actual video presentation samples on the player's edited movie timeline.
import AVFoundation
import Foundation

actor FrameStepper {
    enum Direction { case previous, next }

    enum Failure: LocalizedError {
        case noVideo, noSamples
        var errorDescription: String? {
            switch self {
            case .noVideo: return "This movie contains no video track."
            case .noSamples: return "The movie does not provide sample times for this frame."
            }
        }
    }

    private let asset: AVURLAsset
    private var cached: (AVAssetTrack, [CMTimeMapping])?

    init(url: URL) {
        asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    }

    // A sample cursor reads the container's index. Even a seek near the end of a long
    // MP4 requires no frame decode or scan from the beginning of the asset.
    func target(from current: CMTime, direction: Direction) async throws -> CMTime {
        guard current.isNumeric else { throw Failure.noSamples }
        let (track, edits) = try await loadIndex()
        try Task.checkCancellation()
        guard let i = edits.firstIndex(where: { $0.target.end > current }) else {
            return try boundary(of: edits[edits.count - 1], first: false, track: track)
        }
        let edit = edits[i]
        // Leading/trailing empty edits and audio-only gaps have no displayed frame.
        if current < edit.target.start {
            if direction == .previous && i > 0 { return try boundary(of: edits[i - 1], first: false, track: track) }
            return try boundary(of: edit, first: true, track: track)
        }

        let mediaTime = CMTimeMapTimeFromRangeToRange(current, fromRange: edit.target, toRange: edit.source)
        guard let cursor = track.makeSampleCursor(presentationTimeStamp: mediaTime) else { throw Failure.noSamples }
        let displayed = cursor.presentationTimeStamp
        // A trim can begin before the source's first sample.
        if displayed > mediaTime {
            if direction == .previous && i > 0 { return try boundary(of: edits[i - 1], first: false, track: track) }
            return try boundary(of: edit, first: true, track: track)
        }
        let count: Int64 = direction == .next ? 1 : -1
        // Consecutive samples can share a timestamp. Stop on the next distinct frame time.
        while cursor.stepInPresentationOrder(byCount: count) == count {
            try Task.checkCancellation()
            let pts = cursor.presentationTimeStamp
            if pts == displayed { continue }
            if pts >= edit.source.end { break }
            if pts < edit.source.start {
                if pts + cursor.currentSampleDuration > edit.source.start && displayed > edit.source.start {
                    return edit.target.start
                }
                break
            }
            return movieTime(of: pts, in: edit)
        }
        let j = direction == .next ? i + 1 : i - 1
        if edits.indices.contains(j) { return try boundary(of: edits[j], first: direction == .next, track: track) }
        return try boundary(of: edit, first: direction == .previous, track: track)
    }

    private func loadIndex() async throws -> (AVAssetTrack, [CMTimeMapping]) {
        if let cached { return cached }
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Failure.noVideo }
        let segments = try await track.load(.segments)
        var edits = [CMTimeMapping]()
        for segment in segments where !segment.isEmpty {
            let edit = segment.timeMapping
            if edit.source.duration > .zero && edit.target.duration > .zero { edits.append(edit) }
        }
        edits.sort { $0.target.start < $1.target.start }
        guard !edits.isEmpty, try await track.load(.canProvideSampleCursors) else { throw Failure.noSamples }
        cached = (track, edits)
        return (track, edits)
    }

    private func boundary(of edit: CMTimeMapping, first: Bool, track: AVAssetTrack) throws -> CMTime {
        let at = first ? edit.source.start : edit.source.end
        guard let cursor = track.makeSampleCursor(presentationTimeStamp: at) else { throw Failure.noSamples }
        if first {
            // The first movie frame may be the visible tail of a trimmed source sample.
            while cursor.presentationTimeStamp < edit.source.start &&
                    cursor.presentationTimeStamp + cursor.currentSampleDuration <= edit.source.start {
                guard cursor.stepInPresentationOrder(byCount: 1) == 1 else { throw Failure.noSamples }
            }
        } else {
            while cursor.presentationTimeStamp >= edit.source.end {
                guard cursor.stepInPresentationOrder(byCount: -1) == -1 else { throw Failure.noSamples }
            }
        }
        let pts = cursor.presentationTimeStamp
        guard pts < edit.source.end, pts + cursor.currentSampleDuration > edit.source.start else { throw Failure.noSamples }
        return movieTime(of: pts, in: edit)
    }

    private func movieTime(of pts: CMTime, in edit: CMTimeMapping) -> CMTime {
        // Raw media PTS can include B-frame decoder preroll. AVPlayer seeks in movie time.
        if pts <= edit.source.start { return edit.target.start }
        return CMTimeMapTimeFromRangeToRange(pts, fromRange: edit.source, toRange: edit.target)
    }
}

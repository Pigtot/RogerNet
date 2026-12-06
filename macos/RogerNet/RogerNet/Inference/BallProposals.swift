// Extract current-frame ball candidates from real luma/chroma and one earlier decoded frame.
import CoreVideo
import Foundation
import simd

struct BallProposal {
    let x: Float
    let y: Float
    let features: [Float]
    let prior: Float
}

final class BallImage {
    let width: Int
    let height: Int
    private let buffer: CVPixelBuffer
    private let lum: UnsafePointer<UInt8>
    private let uv: UnsafePointer<UInt8>
    private let pitch: Int
    private let chromaPitch: Int

    init?(_ buffer: CVPixelBuffer) {
        guard CVPixelBufferGetPlaneCount(buffer) == 2,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        guard let y = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let c = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else {
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            return nil
        }
        self.buffer = buffer
        lum = UnsafeRawPointer(y).assumingMemoryBound(to: UInt8.self)
        uv = UnsafeRawPointer(c).assumingMemoryBound(to: UInt8.self)
        width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        height = CVPixelBufferGetHeightOfPlane(buffer, 0)
        pitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        chromaPitch = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
    }

    deinit { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

    private struct Peak {
        let x, y: Int
        let prior: Float
    }

    func proposals(previous: BallImage, older: BallImage? = nil, ranker: BallAppearanceRanker? = nil) -> [BallProposal] {
        guard width == previous.width, height == previous.height else { return [] }
        let step = max(1, Int((Double(height)/540).rounded()))
        let gridWidth = (width+step-1)/step, gridHeight = (height+step-1)/step
        guard min(gridWidth,gridHeight) > 12 else { return [] }
        let earlier = older ?? previous
        let size = gridWidth*gridHeight
        var first = [Int16](repeating: 0, count: size)
        var response = first, motion = first, yellow = first
        for gy in 0..<gridHeight {
            let py=gy*step, row=py*pitch, p=py*previous.pitch, o=py*earlier.pitch
            let uvRow=py/2*chromaPitch, earlierRow=py/2*earlier.chromaPitch
            for gx in 0..<gridWidth {
                let px=gx*step, i=gy*gridWidth+gx, j=px/2*2
                let light=Int(lum[row+px]), cb=Int(uv[uvRow+j]), cr=Int(uv[uvRow+j+1])
                let old=Int(earlier.lum[o+px])
                let dy=max(light-Int(previous.lum[p+px]), light-old)
                let chromatic=abs(cb-Int(earlier.uv[earlierRow+j]))+abs(cr-Int(earlier.uv[earlierRow+j+1]))
                first[i]=Int16(light)
                motion[i]=Int16(max(0,dy)+min(100,chromatic))
                yellow[i]=Int16(max(0, 147-cb))
                response[i]=Int16(light)+yellow[i]+Int16(max(0,dy)/2)
            }
        }
        func peaks(_ signal: [Int16], kind: Int, limit: Int) -> [Peak] {
            let tile=10, nx=(gridWidth+tile-1)/tile, ny=(gridHeight+tile-1)/tile
            var best=[Peak?](repeating:nil,count:nx*ny)
            for gy in 4..<gridHeight-4 {
                let py=gy*step, row=gy*gridWidth
                for gx in 4..<gridWidth-4 {
                    let g=row+gx, v=Int(signal[g]), px=gx*step
                    guard v >= Int(signal[g-1]), v >= Int(signal[g+1]),
                          v >= Int(signal[g-gridWidth]), v >= Int(signal[g+gridWidth]) else { continue }
                    let a=Int(signal[g-4]),b=Int(signal[g+4]),c=Int(signal[g-4*gridWidth]),e=Int(signal[g+4*gridWidth])
                    let contrast=v-(a+b+c+e)/4
                    guard contrast >= (kind == 3 ? 13 : 4) else { continue }
                    let old=Int(previous.lum[py*previous.pitch+px])
                    let d=Int(first[g])-old
                    let diff=Int(motion[g]), color=Int(yellow[g])
                    var prior: Int
                    switch kind {
                    case 0:
                        guard d >= 4 else { continue }
                        prior=min(120,contrast)*2+min(120,d)+min(42,max(0,color-15))*2
                    case 1:
                        guard diff >= 4 || color > 32 else { continue }
                        prior=min(175,contrast)*2+min(120,diff)+min(50,color)*2
                    case 2:
                        guard diff >= 12 else { continue }
                        prior=min(160,contrast)*2+min(120,diff)+min(75,Int(first[g])/2)
                    default:
                        // Real tennis broadcasts can repeat an image. A compact static
                        // bright spot is still tested against appearance on the current frame.
                        prior=min(150,contrast)*3+min(80,color)
                    }
                    prior -= min(90,(abs(a-b)+abs(c-e))/2)
                    let slot=(gy/tile)*nx+gx/tile
                    if Float(prior) > (best[slot]?.prior ?? -.infinity) {
                        best[slot]=Peak(x:px,y:py,prior:Float(prior))
                    }
                }
            }
            return Array(best.compactMap { $0 }.sorted { $0.prior > $1.prior }.prefix(limit))
        }
        let scale=max(0.35, min(1.3, Double(width*height)/2073600))
        let lists=[peaks(first,kind:0,limit:Int(350*scale)),peaks(response,kind:1,limit:Int(420*scale)),
                   peaks(motion,kind:2,limit:Int(340*scale)),peaks(first,kind:3,limit:Int(220*scale))]
        var seen = Set<Int>()
        var candidates: [(peak: Peak, branch: Int, motion: Float, score: Float)] = []
        for (branch, list) in lists.enumerated() {
            for peak in list {
                let key = (peak.y / step) * gridWidth + peak.x / step
                guard seen.insert(key).inserted else { continue }
                let energy = Float(motion[key])
                var score: Float = 0
                if let ranker, ranker.hasCompactRanker {
                    var compact = centerFeatures(peak, previous: previous)
                    compact.append(Float(branch))
                    compact.append(energy)
                    for site in Self.compactOffsets {
                        appendPatchSite(site, around: peak, earlier: earlier, step: step, to: &compact)
                    }
                    score = ranker.compactScore(compact)
                }
                candidates.append((peak, branch, energy, score))
            }
        }
        // The exporter requests every center. At inference the cheap patch model removes
        // distractors before evaluation of the multiscale rings and the larger forest.
        if ranker?.hasCompactRanker == true {
            candidates.sort { $0.score > $1.score }
            candidates = Array(candidates.prefix(100))
        }
        return candidates.map { peak, branch, energy, _ in
            var input = appearance(peak, previous: previous, step: step)
            input.append(Float(branch))
            input.append(energy)
            for site in Self.fullOffsets {
                appendPatchSite(site, around: peak, earlier: earlier, step: step, to: &input)
            }
            return BallProposal(x: Float(peak.x) / Float(width), y: Float(peak.y) / Float(height),
                                features: input, prior: peak.prior)
        }
    }

    private static let compactOffsets = [(0,-4),(-4,0),(4,0),(0,4),(-4,-4),(4,-4),(-4,4),(4,4)]
    private static let fullOffsets = [-4,-2,0,2,4].flatMap { y in [-4,-2,0,2,4].map { x in (x,y) } }

    private func centerFeatures(_ peak: Peak, previous: BallImage) -> [Float] {
        let x = peak.x, y = peak.y
        let center = Int(lum[y * pitch + x]), chroma = y / 2 * chromaPitch + x / 2 * 2
        return [Float(x)/Float(width), Float(y)/Float(height), Float(center),
                Float(uv[chroma]), Float(uv[chroma+1]), Float(center - Int(previous.lum[y*previous.pitch+x])), peak.prior]
    }

    private func appendPatchSite(_ site: (Int, Int), around peak: Peak, earlier: BallImage, step: Int,
                                 to features: inout [Float]) {
        let x = peak.x, y = peak.y
        let sx = min(width-1, max(0, x+site.0*step)), sy = min(height-1, max(0, y+site.1*step))
        let centerY = Int(lum[y*pitch+x]), centerC = y/2*chromaPitch+x/2*2
        let sampledY = Int(lum[sy*pitch+sx]), sampledC = sy/2*chromaPitch+sx/2*2
        features.append(Float(centerY - sampledY))
        features.append(Float(Int(uv[centerC]) - Int(uv[sampledC])))
        features.append(Float(Int(uv[centerC+1]) - Int(uv[sampledC+1])))
        features.append(Float(sampledY - Int(earlier.lum[sy*earlier.pitch+sx])))
    }

    // Multi-scale rings capture the ball's compact shape, background contrast, and
    // the motion of the larger object when a wristband, shoe or scoreboard is proposed.
    private func appearance(_ peak: Peak, previous: BallImage, step: Int) -> [Float] {
        let x = peak.x, y = peak.y, i = y*pitch+x, k = (y/2)*chromaPitch+(x/2)*2
        let center = Int(lum[i]), cb = Int(uv[k]), cr = Int(uv[k+1])
        var features = centerFeatures(peak, previous: previous)
        features.reserveCapacity(165)
        for distance in [1, 2, 3, 5, 8, 13, 24] {
            let r = distance*step
            let d = max(1, r*3/4)
            let offsets = [(-r,0),(r,0),(0,-r),(0,r),(-d,-d),(-d,d),(d,-d),(d,d)]
            var intensity: [Int] = []
            var movement = 0, bright = 0, chromaB = 0, chromaR = 0
            for (dx,dy) in offsets {
                let sx = min(width-1,max(0,x+dx)), sy = min(height-1,max(0,y+dy))
                let val = Int(lum[sy*pitch+sx]), older = Int(previous.lum[sy*previous.pitch+sx])
                let uvIndex = sy/2*chromaPitch + sx/2*2
                intensity.append(val)
                movement += abs(val-older)
                if val > center-20 { bright += 1 }
                chromaB += Int(uv[uvIndex])
                chromaR += Int(uv[uvIndex+1])
            }
            let opposite = (abs(intensity[0]-intensity[1])+abs(intensity[2]-intensity[3]) +
                            abs(intensity[4]-intensity[7])+abs(intensity[5]-intensity[6]))/4
            intensity.sort()
            features.append(contentsOf: [Float(center-intensity[3]),Float(center-intensity[6]),
                                         Float(intensity[6]-intensity[1]),Float(opposite),Float(bright),
                                         Float(movement)/8,Float(cb)-Float(chromaB)/8,Float(cr)-Float(chromaR)/8])
        }
        return features
    }
}
// Evaluate only neighborhoods proposed by the dense image model. A second detector can then check a shoe or line against the original 1080p pixels.
extension BallImage {
    func guidedScore(x nx: Double, y ny: Double, previous: BallImage, earlier: BallImage, model: BallAppearanceRanker) -> (x: Double, y: Double, score: Double)? {
        let step = max(1,Int((Double(height)/540).rounded())), radius = step*4
        let x0 = Int(nx*Double(width))/step*step, y0 = Int(ny*Double(height))/step*step
        var picks: [(peak: Peak, branch: Int, energy: Float)] = []
        for y in stride(from: y0-radius, through: y0+radius, by: step) {
            for x in stride(from:x0-radius,through:x0+radius,by:step) {
                guard y >= radius && y < height-radius && x >= radius && x < width-radius else { continue }
                let index=y*pitch+x, uvIndex=y/2*chromaPitch+(x/2)*2
                let center=Int(lum[index]), cb=Int(uv[uvIndex]), cr=Int(uv[uvIndex+1])
                let old=Int(previous.lum[y*previous.pitch+x]), older=Int(earlier.lum[y*earlier.pitch+x])
                let ci=y/2*earlier.chromaPitch+(x/2)*2
                let pastColor=abs(cb-Int(earlier.uv[ci]))+abs(cr-Int(earlier.uv[ci+1]))
                let d=center-old, energy=max(0,max(d,center-older))+min(100,pastColor)
                let a=Int(lum[index-radius]), b=Int(lum[index+radius]), c=Int(lum[index-radius*pitch]), e=Int(lum[index+radius*pitch])
                let contrast=center-(a+b+c+e)/4, color=max(0,147-cb)
                let branch = d >= 4 ? 0 : (energy >= 12 ? 2 : 3)
                var prior: Int
                switch branch {
                case 0: prior = min(120,contrast)*2+min(120,d)+min(42,max(0,color-15))*2
                case 2: prior = min(160,contrast)*2+min(120,energy)+min(75,center/2)
                default: prior = min(150,contrast)*3+min(80,color)
                }
                prior -= min(90,(abs(a-b)+abs(c-e))/2)
                picks.append((Peak(x:x,y:y,prior:Float(prior)),branch,Float(energy)))
            }
        }
        picks.sort { $0.peak.prior > $1.peak.prior }
        var best: (x: Double, y: Double, score: Double)?
        for (peak,branch,energy) in picks.prefix(5) {
            var features = appearance(peak,previous:previous,step:step)
            features.append(Float(branch))
            features.append(energy)
            for site in Self.fullOffsets { appendPatchSite(site, around:peak,earlier:earlier,step:step,to:&features) }
            let score=Double(model.score(features))
            if score > (best?.score ?? -.infinity) { best=(Double(peak.x)/Double(width),Double(peak.y)/Double(height),score) }
        }
        return best
    }
}

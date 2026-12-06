// Test the actual native gradient stroke on a CPU bitmap, without an application or window.
import SwiftUI

@main enum CheckGradientRibbons {
    static let width = 320, height = 70
    static let amber = NSColor(srgbRed:1,green:0.76,blue:0.24,alpha:1)
    static func render(_ runs: [[RibbonKnot]], style: ForecastRibbon.Style) -> [UInt8] {
        var pixels = [UInt8](repeating:0,count:width*height*4)
        pixels.withUnsafeMutableBytes { ptr in
            let cg = CGContext(data:ptr.baseAddress,width:width,height:height,bitsPerComponent:8,bytesPerRow:width*4,
                               space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
            for run in runs { ForecastRibbon.paint(run,smoothed:false,ink:amber,style:style,in:cg) }
        }
        return pixels
    }
    static func benchmark(_ size: CGSize) {
        let width = Int(size.width), height = Int(size.height)
        let gc = CGContext(data:nil,width:width,height:height,bitsPerComponent:8,bytesPerRow:width*4,
                           space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue)!
        var elapsed: [Double] = []
        let methods: [RibbonTip] = [.square,.triangle,.diamond,.circle,.diamond]
        for frame in 0..<32 {
            let start = ProcessInfo.processInfo.systemUptime
            for (n, tip) in methods.enumerated() {
                // Five overlapping stress paths with turns; no model accuracy is measured here.
                let knots = (0...6).map { i -> RibbonKnot in
                    let t = Double(i)/2, wobble = sin(Double(i*2+n)+Double(frame)*0.01)
                    return RibbonKnot(time:t, point:CGPoint(x:(0.13 + 0.105*Double(i))*size.width,
                                                            y:(0.48 + 0.19*wobble)*size.height))
                }
                ForecastRibbon.paint(knots,smoothed:true,ink:amber,style:.init(horizon:3,tip:tip,role:n == 0 ? .selectedBall : (n < 3 ? .comparison : .player)),in:gc)
            }
            gc.flush()
            if frame >= 4 { elapsed.append((ProcessInfo.processInfo.systemUptime-start)*1000) }
        }
        elapsed.sort()
        print(String(format:"Five CPU bitmap paths at %d×%d: %.2f ms median, %.2f ms P95 (28 warm draws).",
                     width,height,elapsed[elapsed.count/2],elapsed[Int(0.95*Double(elapsed.count-1))]))
    }
    static func main() {
        let trail = [RibbonKnot(time:0,point:.init(x:10,y:35)),RibbonKnot(time:3,point:.init(x:310,y:35))]
        let slices = ForecastRibbon.slices(trail,horizon:3)
        precondition(slices.count == 20 && slices.first?.knots.first?.point == trail[0].point &&
                     slices.last?.knots.last?.point == trail[1].point)
        for (left,right) in zip(slices,slices.dropFirst()) {
            precondition(left.knots.last!.point == right.knots.first!.point)
            precondition(abs(right.distanceBefore-left.distanceBefore-15)<0.00001)
        }
        let loop = [RibbonKnot(time:0,point:.init(x:10,y:20)),RibbonKnot(time:1,point:.init(x:80,y:45)),
                    RibbonKnot(time:2,point:.init(x:15,y:22)),RibbonKnot(time:3,point:.init(x:80,y:45))]
        let curved = ForecastRibbon.samples(loop), pieces = ForecastRibbon.slices(curved,horizon:3)
        for point in curved {
            precondition(pieces.contains { $0.knots.contains { $0.time == point.time && $0.point == point.point } })
        }
        let normal = render([trail],style:.init(horizon:3))
        let opaque = render([trail],style:.init(horizon:3,opaque:true))
        func pixel(_ image:[UInt8], _ x:Int, _ y:Int) -> [UInt8] {
            Array(image[4*(y*width+x)..<4*(y*width+x)+4])
        }
        let early = pixel(normal,11,35), middle = pixel(normal,153,35), late = pixel(normal,308,35)
        func straight(_ p:[UInt8]) -> [Int] { p.prefix(3).map { Int((Double($0)*255/Double(p[3])).rounded()) } }
        for p in [early,middle,late] { precondition((143...147).contains(p[3])) }
        let rgb = [straight(early), straight(middle), straight(late)]
        precondition(rgb[0][0] >= 60 && rgb[0][1] < 25 && rgb[0][2] > 78)
        precondition(rgb[1][0] < 49 && rgb[1][1] > 125 && rgb[1][2] > 120)
        precondition(rgb[2][0] > 235 && rgb[2][1] > 216 && rgb[2][2] < 54)
        func widthOfBand(_ image:[UInt8]) -> Int { (0..<height).filter { pixel(image,150,$0)[3] >= 127 }.count }
        precondition(widthOfBand(normal) == 16)
        precondition(pixel(normal,150,25)[3] == 0 && pixel(normal,150,45)[3] == 0)
        precondition(pixel(opaque,25,35)[3] == 255 && pixel(opaque,298,35)[3] == 255)
        let compact = render([trail],style:.init(horizon:3,compact:true))
        let swatch = render([trail],style:.init(horizon:3,compact:true,swatch:true))
        precondition((4...6).contains(widthOfBand(compact)) && (4...5).contains(widthOfBand(swatch)))
        let crossing = [RibbonKnot(time:0,point:.init(x:30,y:35)),RibbonKnot(time:1,point:.init(x:280,y:35)),RibbonKnot(time:3,point:.init(x:60,y:35))]
        precondition((143...147).contains(pixel(render([crossing],style:.init(horizon:3)),170,35)[3]))
        var signatures = Set<[Bool]>()
        for tip in [RibbonTip.square,.triangle,.diamond,.circle] {
            let dashed = render([trail],style:.init(horizon:3,opaque:true,patterned:true,tip:tip))
            signatures.insert((11..<300).map { pixel(dashed,$0,35)[3] > 196 })
        }
        precondition(signatures.count == 4)
        let left = [trail[0],RibbonKnot(time:1,point:.init(x:80,y:35))]
        let right = [RibbonKnot(time:2,point:.init(x:190,y:35)),trail[1]]
        let gap = render([left,right],style:.init(horizon:3))
        precondition(pixel(gap,140,35)[3] == 0)
        print("Sixteen-point selected Viridis stroke; compact width 5.5 pt; swatch 4.6 pt. Curved samples and gaps preserved, 4 accessible dash codes.")
        print("Observed straight RGB (purple, teal, yellow) \(rgb), alpha \(early[3])/255 including self-crossings; opaque mode 255. No halo or centre line.")
        if CommandLine.arguments.contains("--timing") {
            benchmark(CGSize(width:360,height:202))
            benchmark(CGSize(width:960,height:540))
        }
    }
}

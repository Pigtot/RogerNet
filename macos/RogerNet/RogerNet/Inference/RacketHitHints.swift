// Find past racket contacts from the ball's motion. Hands-free timing requires consecutive votes.
import Foundation

struct RacketHitHint: Equatable, Sendable {
    let contact: Double
    let availableAt: Double
}
struct RacketHitHints: Sendable {
    private struct Node: Sendable { let left, right, feature: Int; let threshold, probability: Double }
    private let nodes: [Node]
    private let roots: [Int]
    let threshold: Double

    init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 32, data.prefix(8) == Data("RGHINT01".utf8) else { throw CocoaError(.fileReadCorruptFile) }
        let decoded: ([Int], [Node], Double) = try data.withUnsafeBytes { raw in
            func u32(_ i: Int) -> Int { Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: i, as: UInt32.self))) }
            func i32(_ i: Int) -> Int { Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: i, as: Int32.self))) }
            func dbl(_ i: Int) -> Double { Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: i, as: UInt64.self))) }
            let trees = u32(16), count = u32(20), p = dbl(24)
            guard u32(8) == 1, u32(12) == 102, (1...512).contains(trees), (1...400_000).contains(count),
                  data.count == 32 + 4*trees + 28*count, (0...1).contains(p) else { throw CocoaError(.fileReadCorruptFile) }
            let roots=(0..<trees).map { u32(32+4*$0) }
            guard roots.first == 0, roots.last! < count, zip(roots, roots.dropFirst()).allSatisfy({ $0 < $1 }) else {throw CocoaError(.fileReadCorruptFile)}
            var ns=[Node](); ns.reserveCapacity(count)
            for i in 0..<count {
                let j=32+4*trees+28*i,l=i32(j),r=i32(j+4),f=i32(j+8),t=dbl(j+12),v=dbl(j+20)
                guard (0...1).contains(v), t.isFinite, (l == -1 && r == -1) || (l>i && r>i && l<count && r<count && (0..<102).contains(f)) else {throw CocoaError(.fileReadCorruptFile)}
                ns.append(Node(left:l,right:r,feature:f,threshold:t,probability:v))
            }
            return (roots,ns,p)
        }
        roots=decoded.0;nodes=decoded.1;threshold=decoded.2
    }

    func probability(_ x: [Float]) -> Double {
        guard x.count==102 else {return 0}
        var sum=0.0
        for root in roots {
            var i=root
            while nodes[i].left != -1 {let n=nodes[i];i=Double(x[n.feature])<=n.threshold ? n.left : n.right}
            sum+=nodes[i].probability
        }
        return sum/Double(roots.count)
    }

    // Fifteen source-clock bins, ending four frames after the candidate contact. The slopes
    // and turns on both sides of that past instant are available when the hint is issued.
    static func features(_ points: ArraySlice<SIMD2<Double>?>) -> [Float]? {
        guard points.count==15 else {return nil}
        let p=Array(points)
        guard p[6...10].compactMap({$0}).count>=2,p[10...14].compactMap({$0}).count>=2,
              let near=p.indices.filter({p[$0] != nil}).min(by:{ abs($0-10)<abs($1-10) }),let anchor=p[near] else {return nil}
        func norm(_ v: SIMD2<Double>) -> Double { hypot(v.x,v.y) }
        var x=[anchor.x,anchor.y]
        for v in p {let q=v.map{($0-anchor)*8} ?? .zero;x += [q.x,q.y]}
        x += p.map{$0 == nil ? 0:1}
        var rates=[SIMD2<Double>](),quality=[Double](),speeds=[Double]()
        for (a,b) in [(0,7),(3,10),(6,10),(7,11),(9,13),(10,14),(11,14)] {
            let inds=(a...b).filter{p[$0] != nil}
            var rate=SIMD2<Double>.zero,err=0.0
            if inds.count>=2 {
                let n=Double(inds.count),mt=Double(inds.reduce(0,+))/n
                let mean=inds.reduce(SIMD2<Double>.zero){$0+p[$1]!}/n
                var denom=0.0
                for k in inds { let dt=(Double(k)-mt)/30;rate+=(p[k]!-mean)*dt;denom+=dt*dt }
                rate/=denom;rate=SIMD2(min(4,max(-4,rate.x)),min(4,max(-4,rate.y)))
                for k in inds {err+=norm(p[k]!-mean-rate*((Double(k)-mt)/30))}
                err/=n
            }
            rates.append(rate);speeds.append(norm(rate));quality += [err,Double(inds.count)/Double(b+1-a)]
        }
        for v in rates{x += [v.x,v.y]};x += quality;x += speeds
        for (i,j) in [(1,5),(2,5),(2,6),(0,6),(3,6)] {
            let u=rates[i],v=rates[j];x += [v.x-u.x,v.y-u.y,(u.x*v.x+u.y*v.y)/max(speeds[i]*speeds[j],1e-6),abs(speeds[i]-speeds[j])]
        }
        return x.map(Float.init)
    }

    // The regular 30 Hz clock uses each observed mark at most once. 25 Hz footage therefore
    // contains empty bins. No interpolation fills them and no later observation moves backwards.
    func scan(_ rows: ArraySlice<BallObservation>, since start: Double, through end: Double,
              agreement: Bool = false) -> [RacketHitHint] {
        guard end.isFinite,start.isFinite,end>=start,start>=0 else {return []}
        let first=Int(ceil(start*30-1e-8)),last=Int(floor(end*30+1e-8))
        guard last>=first,last-first<32_000 else {return []}
        var grid=[SIMD2<Double>?](repeating:nil,count:last-first+1+14)
        for m in rows where m.time>=start && m.time<=end && m.isVisible {
            let bin=Int(ceil(m.time*30-1e-8));if bin>=first && bin<=last {grid[bin-first+14]=SIMD2(m.x!,m.y!)}
        }
        var output=[RacketHitHint](),prior=first-11
        var lastVote: Double?
        for t in first...last {
            if Task.isCancelled {return []}
            let j=t-first
            if agreement && grid[j+14] == nil {lastVote=nil;continue}
            guard t-first>=4,let x=Self.features(grid[j...j+14]) else {lastVote=nil;continue}
            let current=probability(x)
            let previous=lastVote
            lastVote=current
            guard t-prior>=11 else {continue}
            var strongest=t
            if agreement {
                // Validation selected two consecutive votes at 0.55. A tie keeps the later frame.
                guard current>=0.55,let previous,previous>=0.55 else {continue}
                if previous>current {strongest-=1}
            } else if current<threshold {continue}
            prior=t
            output.append(RacketHitHint(contact:Double(strongest-4)/30,availableAt:Double(t)/30))
        }
        return output
    }
}

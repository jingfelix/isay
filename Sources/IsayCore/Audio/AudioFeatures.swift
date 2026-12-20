import Accelerate
import Foundation

/// Reference audio preparation, numerically matching torchaudio's resampler and
/// ZipVoice's `VocosFbank` log-mel features.
package enum AudioFeatures {
    package static let sampleRate = 24000
    private static let size = 1024
    private static let hop = 256
    private static let melCount = 100

    /// Windowed-sinc resampling (Hann window, filter width 6, rolloff 0.99).
    package static func resample(_ samples: [Float], from source: Int, to target: Int = sampleRate) -> [Float] {
        if source == target { return samples }
        var (divisor, remainder) = (source, target)
        while remainder != 0 { (divisor, remainder) = (remainder, divisor % remainder) }
        let (original, new) = (source / divisor, target / divisor)
        let base = Double(min(original, new)) * 0.99
        let width = Int((6 * Double(original) / base).rounded(.up))
        let padded =
            [Float](repeating: 0, count: width) + samples + [Float](repeating: 0, count: width + original)

        let kernelCount = 2 * width + original
        let steps = (padded.count - kernelCount) / original + 1
        var result = [Float](repeating: 0, count: steps * new)
        for phase in 0..<new {
            let kernel = (0..<kernelCount).map { index -> Float in
                let position = Double(index - width) / Double(original) - Double(phase) / Double(new)
                let t = max(-6, min(6, position * base))
                let window = pow(cos(t * .pi / 12), 2)
                let sinc = t == 0 ? 1 : sin(t * .pi) / (t * .pi)
                return Float(sinc * window * base / Double(original))
            }
            padded.withUnsafeBufferPointer { input in
                for step in 0..<steps {
                    vDSP_dotpr(
                        input.baseAddress! + step * original, 1, kernel, 1, &result[step * new + phase],
                        vDSP_Length(kernelCount))
                }
            }
        }
        let count = (samples.count * new + original - 1) / original
        return Array(result.prefix(count))
    }

    /// Log-mel frames in row-major order, `frameCount(samples)` rows of 100 values.
    package static func logMel(_ samples: [Float]) throws -> [Float] {
        let margin = size / 2
        guard samples.count > margin else { throw IsayError("the reference recording is too short") }
        // Reflect both ends without repeating the edge sample.
        let padded =
            samples[1...margin].reversed() + samples
            + samples[(samples.count - margin - 1)..<(samples.count - 1)].reversed()
        let transform = vDSP.FFT(log2n: 10, radix: .radix2, ofType: DSPSplitComplex.self)!
        let available = (padded.count - size) / hop + 1
        let frames = frameCount(samples.count)
        var result: [Float] = []
        result.reserveCapacity(frames * melCount)
        var real = [Float](repeating: 0, count: size / 2)
        var imaginary = real
        var magnitudes = [Float](repeating: 0, count: size / 2 + 1)
        for frame in 0..<min(frames, available) {
            let windowed = vDSP.multiply(padded[(frame * hop)..<(frame * hop + size)], window)
            real.withUnsafeMutableBufferPointer { real in
                imaginary.withUnsafeMutableBufferPointer { imaginary in
                    var split = DSPSplitComplex(
                        realp: real.baseAddress!, imagp: imaginary.baseAddress!)
                    windowed.withUnsafeBytes {
                        vDSP_ctoz(
                            $0.bindMemory(to: DSPComplex.self).baseAddress!, 2, &split, 1,
                            vDSP_Length(size / 2))
                    }
                    withUnsafePointer(to: split) { transform.forward(input: $0.pointee, output: &split) }
                }
            }
            // vDSP returns twice the transform and packs the last bin beside the first.
            magnitudes[0] = abs(real[0]) / 2
            magnitudes[size / 2] = abs(imaginary[0]) / 2
            for bin in 1..<(size / 2) { magnitudes[bin] = hypot(real[bin], imaginary[bin]) / 2 }
            for filter in filters {
                let energy = vDSP.dot(magnitudes[filter.range], filter.weights)
                result.append(log(max(energy, 1e-7)))
            }
        }
        while result.count < frames * melCount { result += result.suffix(melCount) }
        return result
    }

    /// The nearest whole number of hops.
    package static func frameCount(_ sampleCount: Int) -> Int { (sampleCount + hop / 2) / hop }

    private static let window = (0..<size).map {
        Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(size)))
    }

    /// Triangular HTK mel filters without normalization, reduced to their nonzero bins.
    private static let filters: [(range: Range<Int>, weights: [Float])] = {
        let maximum = 2595 * log10(1 + 12000.0 / 700)
        let edges = (0..<(melCount + 2)).map {
            700 * (pow(10, maximum * Double($0) / Double(melCount + 1) / 2595) - 1)
        }
        return (0..<melCount).map { index in
            let weights = (0...(size / 2)).map { bin -> Float in
                let frequency = 12000 * Double(bin) / Double(size / 2)
                let rising = (frequency - edges[index]) / (edges[index + 1] - edges[index])
                let falling = (edges[index + 2] - frequency) / (edges[index + 2] - edges[index + 1])
                return Float(max(0, min(rising, falling)))
            }
            let first = weights.firstIndex { $0 > 0 } ?? 0
            let last = weights.lastIndex { $0 > 0 } ?? 0
            return (first..<(last + 1), Array(weights[first...last]))
        }
    }()
}

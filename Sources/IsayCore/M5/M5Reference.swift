import Foundation

/// Prepares the reference recording the way M5-TTS does.
package enum M5Reference {
    private static let sampleRate = Double(AudioFeatures.sampleRate)
    /// Pauses at least this long are shortened to twice the margin.
    private static let pause = Int(0.15 * sampleRate)
    private static let margin = Int(0.05 * sampleRate)

    /// Raises 24 kHz samples to full scale and shortens pauses.
    package static func prepare(_ samples: [Float]) throws -> [Float] {
        let peak = samples.reduce(Float(0)) { max($0, abs($1)) }
        guard peak > 0, samples.allSatisfy(\.isFinite) else {
            throw IsayError("the reference recording is silent or contains invalid samples")
        }
        let samples = samples.map { $0 / (peak + 1e-8) }
        let threshold: Float = Double(samples.count) / sampleRate > 10 ? 0.02 : 0.015
        let loud = samples.indices.filter { abs(samples[$0]) > threshold }

        var result: [Float] = []
        func append(_ start: Int, _ end: Int) {
            result += samples[max(0, start - margin)..<min(samples.count, end + margin)]
        }
        var start = loud[0]
        for (previous, next) in zip(loud, loud.dropFirst()) where next - previous - 1 >= pause {
            append(start, previous + 1)
            start = next
        }
        let last = loud[loud.count - 1] + 1
        append(start, samples.count - last >= pause ? last : samples.count)
        return result
    }
}

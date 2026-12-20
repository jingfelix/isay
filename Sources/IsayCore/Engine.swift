import Foundation
import MLX
import MLXRandom

public struct GenerationRequest: Codable, Equatable {
    public var text: String
    public var reference: String
    public var referenceText: String
    public var output: String
    public var steps: Int
    public var speed: Double
    public var minChars: Int
    public var seed: UInt64

    enum CodingKeys: String, CodingKey {
        case text, reference, output, steps, speed, seed
        case referenceText = "reference_text"
        case minChars = "min_chars"
    }

    public init(
        text: String, reference: String, referenceText: String, output: String, steps: Int = 4,
        speed: Double = 1, minChars: Int = 10, seed: UInt64 = 42
    ) {
        self.text = text
        self.reference = reference
        self.referenceText = referenceText
        self.output = output
        self.steps = steps
        self.speed = speed
        self.minChars = minChars
        self.seed = seed
    }

    public func validate() throws {
        func isBlank(_ text: String) -> Bool {
            text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        if isBlank(text) { throw IsayError("text to synthesize is required") }
        if isBlank(reference) || isBlank(referenceText) {
            throw IsayError("reference audio and transcript are required")
        }
        if isBlank(output) { throw IsayError("output path is required") }
        guard steps >= 1, speed > 0, speed.isFinite, minChars >= 1 else {
            throw IsayError("invalid synthesis parameters")
        }
    }
}

public struct GenerationResult: Codable, Equatable {
    public var sampleCount: Int
    public var durationSeconds: Double
    public var elapsedSeconds: Double

    enum CodingKeys: String, CodingKey {
        case sampleCount = "num_samples"
        case durationSeconds = "duration_seconds"
        case elapsedSeconds = "elapsed_seconds"
    }

    public init(sampleCount: Int, durationSeconds: Double, elapsedSeconds: Double) {
        self.sampleCount = sampleCount
        self.durationSeconds = durationSeconds
        self.elapsedSeconds = elapsedSeconds
    }
}

/// Anything that can turn a request into a WAV file.
public protocol SpeechGenerator: AnyObject {
    func generate(
        _ request: GenerationRequest, progress: (String) -> Void, isCancelled: () -> Bool
    ) throws -> GenerationResult
}

/// Loaded models. One engine handles any number of requests, one at a time.
public final class Engine: SpeechGenerator {
    private static let featureScale: Float = 0.1
    /// Quieter references are raised to this level, and the result is lowered again.
    private static let targetRMS: Float = 0.1
    /// Temporary buffers that may be in flight before the CPU waits for the GPU. This
    /// is the smallest value that does not slow down ordinary sentences; without it,
    /// the buffers of every layer exist at once.
    private static let workingMemory = 45 << 20
    /// Frames for one pass, including the reference: about 43 seconds.
    private static let comfortableFrames = 4096

    private let tokenizer: Tokenizer
    private let model: ZipVoice
    private let vocoder: Vocos

    public init(files: ModelFiles) throws {
        try files.validate()
        // MLX releases temporary buffers when the command buffer that used them ends,
        // so short command buffers keep fewer alive. It reads this before its first use.
        setenv("MLX_MAX_OPS_PER_BUFFER", "5", 0)
        // Return finished buffers to the system rather than keep them for reuse.
        Memory.cacheLimit = 0
        tokenizer = try Tokenizer(
            tokens: files.tokens, lexicon: files.lexicon, espeakData: files.espeakData)
        let weights = try Weights(url: files.weights)
        model = try ZipVoice(weights)
        vocoder = try Vocos(weights)
        Memory.memoryLimit = weights.byteCount + Self.workingMemory
    }

    public func generate(
        _ request: GenerationRequest, progress: (String) -> Void = { _ in },
        isCancelled: () -> Bool = { false }
    ) throws -> GenerationResult {
        try request.validate()
        // Without this, an MLX failure such as running out of memory ends the process.
        return try withError { errors in
            try generate(request, progress: progress) {
                try errors.check()
                if isCancelled() { throw CancellationError() }
            }
        }
    }

    private func generate(
        _ request: GenerationRequest, progress: (String) -> Void, checkpoint: () throws -> Void
    ) throws -> GenerationResult {
        let started = Date()

        let recording = try WAVReader(url: URL(fileURLWithPath: request.reference))
        var prompt = AudioFeatures.resample(recording.samples, from: recording.sampleRate)
        let rms = (prompt.reduce(Float(0)) { $0 + $1 * $1 } / Float(prompt.count)).squareRoot()
        guard rms.isFinite, rms > 0 else {
            throw IsayError("the reference recording is silent or contains invalid samples")
        }
        let gain = max(1, Self.targetRMS / rms)
        if gain > 1 { prompt = prompt.map { $0 * gain } }
        let logMel = try AudioFeatures.logMel(prompt)
        let features = MLXArray(
            logMel.map { $0 * Self.featureScale },
            [logMel.count / ZipVoice.featureDimension, ZipVoice.featureDimension])
        let promptTokens = tokenizer.encode(request.referenceText)
        guard !promptTokens.isEmpty else {
            throw IsayError("the reference transcript contains no supported characters")
        }

        // Keep an existing output intact until the new one is complete.
        let output = URL(fileURLWithPath: request.output)
        let temporary = output.deletingLastPathComponent()
            .appendingPathComponent(".isay-synthesis-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: temporary) }
        let writer = try WAVWriter(url: temporary, sampleRate: AudioFeatures.sampleRate)

        let promptFrames = features.dim(0)
        let passes = Self.split(request.text, minimumCount: request.minChars).flatMap { sentence in
            divide(sentence) { count in
                ZipVoice.frameCount(
                    promptFrames: promptFrames, promptTokens: promptTokens.count, tokens: count,
                    speed: Float(request.speed)) <= Self.comfortableFrames
            }
        }
        guard !passes.isEmpty else { throw IsayError("the text contains no supported characters") }

        MLXRandom.seed(request.seed)
        for (index, tokens) in passes.enumerated() {
            try autoreleasepool {
                let generated = try model.sample(
                    tokens: promptTokens + tokens, padding: tokenizer.padding,
                    promptTokenCount: promptTokens.count, promptFeatures: features,
                    steps: request.steps, speed: Float(request.speed),
                    checkpoint: checkpoint)
                let samples = try vocoder.decode(
                    generated / Self.featureScale, checkpoint: checkpoint)
                guard samples.allSatisfy(\.isFinite) else {
                    throw IsayError("the model produced invalid audio")
                }
                try writer.write(samples.map { max(-1, min(1, $0)) / gain })
            }
            if passes.count > 1 { progress("Generating… \((index + 1) * 100 / passes.count)%") }
            try checkpoint()
        }
        try writer.finish()
        guard writer.sampleCount > 0 else { throw IsayError("no audio was generated") }
        guard rename(temporary.path, output.path) == 0 else {
            throw IsayError("cannot write \(output.path): \(String(cString: strerror(errno)))")
        }
        return GenerationResult(
            sampleCount: writer.sampleCount,
            durationSeconds: Double(writer.sampleCount) / Double(AudioFeatures.sampleRate),
            elapsedSeconds: Date().timeIntervalSince(started))
    }

    /// Token lists for a sentence, usually just one.
    ///
    /// Memory grows with the square of the length, so a sentence that does not fit in
    /// one pass is divided at the pause or, failing that, the space nearest its middle.
    private func divide(_ text: String, fits: (Int) -> Bool) -> [[Int32]] {
        let tokens = tokenizer.encode(text)
        if tokens.isEmpty { return [] }
        if fits(tokens.count) { return [tokens] }
        let scalars = Array(text.unicodeScalars)
        for separators in ["，、：,:…—", " "] {
            let positions = scalars.indices.dropLast().filter { separators.unicodeScalars.contains(scalars[$0]) }
            if let middle = positions.min(by: { abs($0 - scalars.count / 2) < abs($1 - scalars.count / 2) }) {
                return divide(String(scalars: scalars[...middle]), fits: fits)
                    + divide(String(scalars: scalars[(middle + 1)...]), fits: fits)
            }
        }
        return [tokens]
    }

    /// Split after sentence punctuation, joining sentences shorter than `minimumCount`.
    static func split(_ text: String, minimumCount: Int) -> [String] {
        let terminators = Set("。！？!?；;.\n".unicodeScalars)
        var chunks: [String] = []
        var pending: [Unicode.Scalar] = []
        let scalars = Array(text.unicodeScalars)
        for index in scalars.indices {
            pending.append(scalars[index])
            let isBoundary =
                terminators.contains(scalars[index])
                && (index + 1 == scalars.count || !terminators.contains(scalars[index + 1]))
            let trimmed = String(scalars: pending).trimmingCharacters(in: .whitespacesAndNewlines)
            if isBoundary, trimmed.unicodeScalars.count >= minimumCount {
                chunks.append(trimmed)
                pending = []
            }
        }
        let rest = String(scalars: pending).trimmingCharacters(in: .whitespacesAndNewlines)
        if !rest.isEmpty {
            if chunks.isEmpty { chunks.append(rest) } else { chunks[chunks.count - 1] += rest }
        }
        return chunks
    }
}

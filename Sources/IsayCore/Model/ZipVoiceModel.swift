import Foundation
import MLX
import MLXRandom

/// ZipVoice-Distill with the Vocos vocoder: a whole sentence at once, in a few steps.
final class ZipVoiceModel: VoiceModel {
    private static let featureScale: Float = 0.1
    /// Quieter references are raised to this level, and the result is lowered again.
    private static let targetRMS: Float = 0.1
    /// Temporary buffers that may be in flight before the CPU waits for the GPU. This
    /// is the smallest value that does not slow down ordinary sentences; without it,
    /// the buffers of every layer exist at once.
    private static let workingMemory = 45 << 20
    /// Frames for one pass, including the reference: about 43 seconds. Memory grows
    /// with the square of the length.
    private static let comfortableFrames = 4096

    private let tokenizer: Tokenizer
    private let model: ZipVoice
    private let vocoder: Vocos

    init(files: ZipVoiceFiles) throws {
        // Return finished buffers to the system rather than keep them for reuse.
        Memory.cacheLimit = 0
        tokenizer = try Tokenizer(tokens: files.tokens, espeakData: files.espeakData)
        let weights = try Weights(url: files.weights)
        model = try ZipVoice(weights)
        vocoder = try Vocos(weights)
        Memory.memoryLimit = weights.byteCount + Self.workingMemory
    }

    func parts(
        of request: GenerationRequest, recording: WAVReader, progress: @escaping (String) -> Void,
        checkpoint: @escaping Checkpoint
    ) throws -> [() throws -> [Float]] {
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

        let promptFrames = features.dim(0)
        let passes = Passages.split(request.text, minimumCount: request.minChars).flatMap { sentence in
            Passages.divide(sentence, encode: tokenizer.encode) { tokens in
                ZipVoice.frameCount(
                    promptFrames: promptFrames, promptTokens: promptTokens.count, tokens: tokens.count,
                    speed: Float(request.speed)) <= Self.comfortableFrames
            }
        }
        MLXRandom.seed(request.seed)
        return passes.map { tokens in
            { [self] in
                let generated = try model.sample(
                    tokens: promptTokens + tokens, padding: tokenizer.padding,
                    promptTokenCount: promptTokens.count, promptFeatures: features,
                    steps: request.steps, speed: Float(request.speed), checkpoint: checkpoint)
                return try vocoder.decode(generated / Self.featureScale, checkpoint: checkpoint)
                    .map { max(-1, min(1, $0)) / gain }
            }
        }
    }
}

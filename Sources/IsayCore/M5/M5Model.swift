import Foundation
import MLX
import MLXRandom

/// M5-TTS: a language model that writes speech codes frame by frame, and the codec
/// that turns them into sound.
final class M5Model: VoiceModel {
    /// Frames of 80 ms: at most 40 seconds for one part, as in the original.
    private static let maximumFrames = 500
    /// Parts are divided until they are expected to stay below this length.
    private static let comfortableFrames = 300
    /// The codec adds a short tail that the original also removes.
    private static let tail = 2400
    /// Positions the model was trained on.
    private static let contextLength = 2048
    private static let workingMemory = 64 << 20

    private let text: M5Text
    private let textEmbeddings: EmbeddingTable
    private let language: M5Language
    private let encoder: M5CodecEncoder
    private let decoder: M5CodecDecoder

    init(files: M5Files) throws {
        // Generation allocates the same small buffers again for every frame.
        Memory.cacheLimit = 16 << 20
        text = M5Text(tokenizer: try BytePairTokenizer(url: files.vocabulary))
        textEmbeddings = try EmbeddingTable(url: files.textEmbeddings)
        let weights = try [files.language, files.encoder, files.decoder].map { try Weights(url: $0) }
        language = try M5Language(weights[0])
        encoder = try M5CodecEncoder(weights[1])
        decoder = try M5CodecDecoder(weights[2])
        Memory.memoryLimit = weights.reduce(Self.workingMemory) { $0 + $1.byteCount }
    }

    func parts(
        of request: GenerationRequest, recording: WAVReader, progress: @escaping (String) -> Void,
        checkpoint: @escaping Checkpoint
    ) throws -> [() throws -> [Float]] {
        let prompt = try M5Reference.prepare(
            AudioFeatures.resample(recording.samples, from: recording.sampleRate))
        let promptCodes = encoder.encode(prompt)
        try checkpoint()
        let promptFrames = promptCodes.dim(0)
        let promptEmbeddings = language.embed(promptCodes + 1)
        eval(promptEmbeddings)

        // The model continues the reference: its transcript and the new text come first
        // as one text, and then the speech so far.
        let language = M5Text.Language(of: request.text)
        let transcript = request.referenceText.trimmingCharacters(in: .whitespacesAndNewlines)
        let promptTokens = text.encode(transcript, language).count
        let overhead = text.encode("", language).count
        let passages = Passages.split(
            text.normalize(request.text, language), minimumCount: request.minChars
        ).flatMap { sentence in
            Passages.divide(sentence) { part in
                let part = part.trimmingCharacters(in: .whitespacesAndNewlines)
                return part.isEmpty ? [] : text.encode(transcript + part, language)
            } fits: { tokens in
                (tokens.count - promptTokens) * promptFrames
                    <= Self.comfortableFrames * max(1, promptTokens - overhead)
            }
        }
        let keys = MLXRandom.split(key: MLXRandom.key(request.seed), into: max(1, passages.count))
        return zip(passages, keys).map { tokens, key in
            { [self] in
                let maximumFrames = min(
                    Self.maximumFrames, Self.contextLength - tokens.count - promptFrames)
                guard maximumFrames > 0 else {
                    throw IsayError("the reference recording is too long for the m5 model")
                }
                let (codes, isComplete) = try self.language.generate(
                    prefix: concatenated([textEmbeddings(tokens), promptEmbeddings]),
                    maximumFrames: maximumFrames, key: key, checkpoint: checkpoint)
                if !isComplete {
                    progress("isay: the model did not finish a sentence; try another --seed or shorter sentences")
                }
                guard !codes.isEmpty else { throw IsayError("the model generated no speech") }
                let generated = MLXArray(codes, [codes.count / M5Language.codebooks, M5Language.codebooks])
                let samples = try decoder.decode(
                    concatenated([promptCodes, generated]), from: promptFrames, checkpoint: checkpoint)
                return Array(samples.dropLast(Self.tail))
            }
        }
    }
}

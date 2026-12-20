import Foundation
import MLX

public struct GenerationRequest: Codable, Equatable {
    public var model: VoiceModelName
    public var text: String
    public var reference: String
    public var referenceText: String
    public var output: String
    public var steps: Int
    public var speed: Double
    public var minChars: Int
    public var seed: UInt64

    enum CodingKeys: String, CodingKey {
        case model, text, reference, output, steps, speed, seed
        case referenceText = "reference_text"
        case minChars = "min_chars"
    }

    public init(
        model: VoiceModelName = .zipvoice, text: String, reference: String, referenceText: String,
        output: String, steps: Int = 4, speed: Double = 1, minChars: Int = 10, seed: UInt64 = 42
    ) {
        self.model = model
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
        if model == .m5, speed != 1 { throw IsayError("the m5 model cannot change the speech speed") }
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
        _ request: GenerationRequest, progress: @escaping (String) -> Void,
        isCancelled: @escaping () -> Bool
    ) throws -> GenerationResult
}

/// Generates speech with one loaded model at a time, and one request at a time.
public final class Engine: SpeechGenerator {
    private let root: URL
    private var loaded: (name: VoiceModelName, model: VoiceModel)?

    /// Loads `model` right away. Requests for another one replace it.
    public init(root: URL, model: VoiceModelName) throws {
        self.root = root
        // MLX releases temporary buffers when the command buffer that used them ends,
        // so short command buffers keep fewer alive. It reads this before its first use.
        setenv("MLX_MAX_OPS_PER_BUFFER", "5", 0)
        _ = try load(model)
    }

    private func load(_ name: VoiceModelName) throws -> VoiceModel {
        if let loaded, loaded.name == name { return loaded.model }
        // Release the previous model first, unless the new one is not installed.
        let model: VoiceModel
        switch name {
        case .zipvoice:
            let files = ZipVoiceFiles(root: root)
            try files.validate(name)
            loaded = nil
            model = try ZipVoiceModel(files: files)
        case .m5:
            let files = M5Files(root: root)
            try files.validate(name)
            loaded = nil
            model = try M5Model(files: files)
        }
        loaded = (name, model)
        return model
    }

    public func generate(
        _ request: GenerationRequest, progress: @escaping (String) -> Void = { _ in },
        isCancelled: @escaping () -> Bool = { false }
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
        _ request: GenerationRequest, progress: @escaping (String) -> Void, checkpoint: @escaping Checkpoint
    ) throws -> GenerationResult {
        let model = try load(request.model)
        let started = Date()
        let recording = try WAVReader(url: URL(fileURLWithPath: request.reference))
        let parts = try model.parts(
            of: request, recording: recording, progress: progress, checkpoint: checkpoint)
        guard !parts.isEmpty else { throw IsayError("the text contains no supported characters") }

        // Keep an existing output intact until the new one is complete.
        let output = URL(fileURLWithPath: request.output)
        let temporary = output.deletingLastPathComponent()
            .appendingPathComponent(".isay-synthesis-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: temporary) }
        let writer = try WAVWriter(url: temporary, sampleRate: AudioFeatures.sampleRate)
        for (index, part) in parts.enumerated() {
            try autoreleasepool {
                let samples = try part()
                guard samples.allSatisfy(\.isFinite) else {
                    throw IsayError("the model produced invalid audio")
                }
                try writer.write(samples)
            }
            if parts.count > 1 { progress("Generating… \((index + 1) * 100 / parts.count)%") }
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
}

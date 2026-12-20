import CryptoKit
import Foundation

/// Files that `Setup` produces for one model.
protocol ModelFiles {
    var all: [URL] { get }
}

extension ModelFiles {
    func validate(_ name: VoiceModelName) throws {
        for url in all where !FileManager.default.fileExists(atPath: url.path) {
            throw IsayError(
                "the \(name.rawValue) model is not ready: \(url.path) is missing (run `isay setup"
                    + (name == .zipvoice ? "`)" : " --model \(name.rawValue)`)"))
        }
    }
}

package struct ZipVoiceFiles: ModelFiles {
    private let directory: URL

    package init(root: URL) { directory = root.appendingPathComponent("isay") }

    package var weights: URL { directory.appendingPathComponent("model-fp16.safetensors") }
    package var tokens: URL { directory.appendingPathComponent("tokens.txt") }
    package var espeakData: URL { directory.appendingPathComponent("espeak-ng-data") }
    var all: [URL] { [weights, tokens, espeakData.appendingPathComponent("phondata")] }
}

package struct M5Files: ModelFiles {
    private let directory: URL

    package init(root: URL) { directory = root.appendingPathComponent("m5") }

    package var language: URL { directory.appendingPathComponent("language-fp16.safetensors") }
    package var textEmbeddings: URL { directory.appendingPathComponent("text-embeddings-fp16.safetensors") }
    package var encoder: URL { directory.appendingPathComponent("codec-encoder-fp16.safetensors") }
    package var decoder: URL { directory.appendingPathComponent("codec-decoder-fp16.safetensors") }
    package var vocabulary: URL { directory.appendingPathComponent("vocabulary.bin") }
    var all: [URL] { [language, textEmbeddings, encoder, decoder, vocabulary] }
}

/// Downloads the original models and converts them for this program.
public struct Setup {
    struct Download {
        let url: String
        let sha256: String
        /// Where earlier versions of isay kept the same file.
        var previous: String?
    }

    private static let voiceBase =
        "https://huggingface.co/k2-fsa/ZipVoice/resolve/889dd609a42f0de9cf9aac335eae42677becb1b9/zipvoice_distill/"
    private static let voice = Download(
        url: voiceBase + "model.safetensors",
        sha256: "6a2580c60d47997be75e0b945740169efa2c151cb7f4f0c1b63ddd6ab76dd789",
        previous: "zipvoice-distill/model.safetensors")
    private static let tokens = Download(
        url: voiceBase + "tokens.txt",
        sha256: "ce98c1afc5f7a20c2484dffdd68a1fff0a4a2cc707328833750c4476c37cdbda",
        previous: "zipvoice-distill/tokens.txt")
    private static let vocoder = Download(
        url:
            "https://huggingface.co/charactr/vocos-mel-24khz/resolve/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21/pytorch_model.bin",
        sha256: "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
        previous: "vocos-mel-24khz/pytorch_model.bin")
    /// Only the compiled espeak-ng data inside this package is used.
    private static let espeak = Download(
        url:
            "https://github.com/csukuangfj/piper-phonemize/releases/download/v1.5.0/piper_phonemize-1.5.0-cp311-cp311-macosx_11_0_arm64.whl",
        sha256: "1d185c9521143153b380b40fed32a11e85dfca3e5a36f83540c3d6b72cd6bf7c")

    private static let m5Base =
        "https://huggingface.co/ASLP-lab/M5-TTS-50M-VoiceClone/resolve/22a225e506c7f107503103fd386092f76af5bc5b/"
    private static let m5Language = Download(url: m5Base + "model.safetensors", sha256: "6c1ac8578aafb07d444e284c76d16d6529e87e1971189c76ff1795bf1252d623")
    private static let m5Vocabulary = Download(url: m5Base + "tokenizer/tokenizer.json", sha256: "c8e344fb99b05f0a3f8a126a137d6a21a4af73470548c1a4031c89935e67713d")
    private static let m5Codec = Download(
        url:
            "https://huggingface.co/ASLP-lab/M5-TTS-Audio-Tokenizer/resolve/1466860350eac199280b6eaa8e90e55dc5cf051e/model.safetensors",
        sha256: "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258")

    private let root: URL
    private let model: VoiceModelName
    private let force: Bool
    private let cancellation: Cancellation
    private let report: (String) -> Void
    private let manager = FileManager.default

    public init(
        root: URL, model: VoiceModelName, force: Bool, cancellation: Cancellation = Cancellation(),
        report: @escaping (String) -> Void
    ) {
        self.root = root
        self.model = model
        self.force = force
        self.cancellation = cancellation
        self.report = report
    }

    public func run() throws {
        let work = root.appendingPathComponent(".isay-setup-\(getpid())")
        try manager.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: work) }
        switch model {
        case .zipvoice: try installZipVoice(ZipVoiceFiles(root: root), work)
        case .m5: try installM5(M5Files(root: root), work)
        }
        report("The \(model.rawValue) model is ready in \(root.path)")
    }

    private func installZipVoice(_ files: ZipVoiceFiles, _ work: URL) throws {
        try install([files.weights]) { outputs in
            let voice = try fetch(Self.voice, into: work)
            let vocoder = try fetch(Self.vocoder, into: work)
            report("Converting weights to half precision…")
            try WeightConverter.convert(zipVoice: voice, vocos: vocoder, to: outputs[0])
        }
        try install([files.tokens]) { outputs in
            try manager.copyItem(at: try fetch(Self.tokens, into: work), to: outputs[0])
        }
        try install([files.espeakData]) { outputs in
            let archive = try fetch(Self.espeak, into: work)
            let unpacked = work.appendingPathComponent("espeak")
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
            process.arguments = [
                "-q", archive.path, "piper_phonemize/espeak-ng-data/*", "-d", unpacked.path,
            ]
            try process.run()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { throw IsayError("cannot unpack the espeak-ng data") }
            try manager.moveItem(
                at: unpacked.appendingPathComponent("piper_phonemize/espeak-ng-data"), to: outputs[0])
        }
        try files.validate(model)
    }

    private func installM5(_ files: M5Files, _ work: URL) throws {
        try install([files.vocabulary]) { outputs in
            try BytePairTokenizer.convert(try fetch(Self.m5Vocabulary, into: work), to: outputs[0])
        }
        try install([files.language, files.textEmbeddings]) { outputs in
            let checkpoint = try fetch(Self.m5Language, into: work)
            report("Converting weights to half precision…")
            try WeightConverter.convert(m5: checkpoint, language: outputs[0], textEmbeddings: outputs[1])
        }
        try install([files.encoder, files.decoder]) { outputs in
            let checkpoint = try fetch(Self.m5Codec, into: work)
            report("Converting weights to half precision…")
            try WeightConverter.convert(codec: checkpoint, encoder: outputs[0], decoder: outputs[1])
        }
        try files.validate(model)
    }

    /// Build files beside their destinations, then move them into place only when all
    /// are complete.
    private func install(_ destinations: [URL], _ build: ([URL]) throws -> Void) throws {
        if !force, destinations.allSatisfy({ manager.fileExists(atPath: $0.path) }) { return }
        let partial = destinations.map { $0.appendingPathExtension("part") }
        func removePartial() { partial.forEach { try? manager.removeItem(at: $0) } }
        try manager.createDirectory(
            at: destinations[0].deletingLastPathComponent(), withIntermediateDirectories: true)
        removePartial()
        defer { removePartial() }
        try build(partial)
        for (source, destination) in zip(partial, destinations) {
            if manager.fileExists(atPath: destination.path) { try manager.removeItem(at: destination) }
            try manager.moveItem(at: source, to: destination)
        }
    }

    private func fetch(_ download: Download, into directory: URL) throws -> URL {
        if let previous = download.previous.map({ root.appendingPathComponent($0) }), !force,
            (try? Self.digest(of: previous)) == download.sha256
        {
            report("Using \(previous.path)")
            return previous
        }
        guard let url = URL(string: download.url) else { throw IsayError("invalid URL \(download.url)") }
        let destination = directory.appendingPathComponent(download.sha256)
        report("Downloading \(url.lastPathComponent)…")
        try Downloader(cancellation: cancellation, report: report).download(url, to: destination)
        guard try Self.digest(of: destination) == download.sha256 else {
            throw IsayError("\(url.lastPathComponent) failed its checksum; try again")
        }
        return destination
    }

    private static func digest(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let chunk = try autoreleasepool(invoking: { try handle.read(upToCount: 4 << 20) }), !chunk.isEmpty {
            hash.update(data: chunk)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// A blocking download to a file with progress messages.
private final class Downloader: NSObject, URLSessionDownloadDelegate {
    private let cancellation: Cancellation
    private let report: (String) -> Void
    private let finished = DispatchSemaphore(value: 0)
    private var destination: URL?
    private var failure: Error?
    private var lastPercent = 0

    init(cancellation: Cancellation, report: @escaping (String) -> Void) {
        self.cancellation = cancellation
        self.report = report
    }

    func download(_ url: URL, to destination: URL) throws {
        self.destination = destination
        let session = URLSession(configuration: .ephemeral, delegate: self, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        session.downloadTask(with: url).resume()
        while finished.wait(timeout: .now() + 0.1) == .timedOut {
            if cancellation.isCancelled { throw CancellationError() }
        }
        if let failure { throw IsayError("cannot download \(url.lastPathComponent): \(failure.localizedDescription)") }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData written: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 50_000_000 else { return }
        let percent = Int(totalBytesWritten * 100 / totalBytesExpectedToWrite)
        if percent >= lastPercent + 10 {
            lastPercent = percent
            report("  \(percent)% of \(totalBytesExpectedToWrite >> 20) MiB")
        }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL
    ) {
        do {
            let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200 else { throw IsayError("the server answered with status \(status)") }
            try FileManager.default.moveItem(at: location, to: destination!)
        } catch { failure = error }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        failure = failure ?? error
        finished.signal()
    }
}

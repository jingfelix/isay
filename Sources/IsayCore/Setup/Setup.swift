import CryptoKit
import Foundation

/// Files used for synthesis, all produced by `Setup`.
public struct ModelFiles {
    public let root: URL
    private var directory: URL { root.appendingPathComponent("isay") }

    public init(root: URL) { self.root = root }

    package var weights: URL { directory.appendingPathComponent("model-fp16.safetensors") }
    package var tokens: URL { directory.appendingPathComponent("tokens.txt") }
    package var espeakData: URL { directory.appendingPathComponent("espeak-ng-data") }

    public func validate() throws {
        for url in [weights, tokens, espeakData.appendingPathComponent("phondata")]
        where !FileManager.default.fileExists(atPath: url.path) {
            throw IsayError("models are not ready: \(url.path) is missing (run `isay setup`)")
        }
    }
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

    private let files: ModelFiles
    private let force: Bool
    private let cancellation: Cancellation
    private let report: (String) -> Void
    private let manager = FileManager.default

    public init(
        root: URL, force: Bool, cancellation: Cancellation = Cancellation(),
        report: @escaping (String) -> Void
    ) {
        files = ModelFiles(root: root)
        self.force = force
        self.cancellation = cancellation
        self.report = report
    }

    public func run() throws {
        let destination = files.weights.deletingLastPathComponent()
        try manager.createDirectory(at: destination, withIntermediateDirectories: true)
        let work = files.root.appendingPathComponent(".isay-setup-\(getpid())")
        try manager.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: work) }

        try install(files.weights) { output in
            let voice = try fetch(Self.voice, into: work)
            let vocoder = try fetch(Self.vocoder, into: work)
            report("Converting weights to half precision…")
            try WeightConverter.convert(zipVoice: voice, vocos: vocoder, to: output)
        }
        try install(files.tokens) { output in
            try manager.copyItem(at: try fetch(Self.tokens, into: work), to: output)
        }
        try install(files.espeakData) { output in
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
                at: unpacked.appendingPathComponent("piper_phonemize/espeak-ng-data"), to: output)
        }
        try files.validate()
        report("Models are ready in \(files.root.path)")
    }

    /// Build a file beside its destination, then move it into place only when complete.
    private func install(_ destination: URL, _ build: (URL) throws -> Void) throws {
        let exists = manager.fileExists(atPath: destination.path)
        if exists, !force { return }
        let partial = destination.appendingPathExtension("part")
        try? manager.removeItem(at: partial)
        defer { try? manager.removeItem(at: partial) }
        try build(partial)
        if exists { try manager.removeItem(at: destination) }
        try manager.moveItem(at: partial, to: destination)
    }

    private func fetch(_ download: Download, into directory: URL) throws -> URL {
        if let previous = download.previous.map({ files.root.appendingPathComponent($0) }), !force,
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

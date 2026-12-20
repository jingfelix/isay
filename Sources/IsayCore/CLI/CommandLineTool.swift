import Foundation

/// The `isay` command.
public struct CommandLineTool {
    static let usage = """
        isay clones a voice from a reference WAV and synthesizes speech locally.

        Usage:
          isay setup [options]
          isay record -o FILE [options]
          isay serve [options]
          isay synthesize [options] <text>
          isay [options] <text>

        Setup options:
          --model NAME           model to install: zipvoice or m5 (default: zipvoice)
          --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)
          --force                download and convert the models again

        Record options:
          -o, --output FILE      output WAV file (required)
          --duration DURATION    stop automatically, for example 10s
          --sample-rate HZ       sample rate (default: 48000)
          --channels N           1 for mono or 2 for stereo (default: 1)
          --force                replace an existing output file

        Serve options:
          --socket PATH          Unix socket (default: $ISAY_SOCKET or user cache)
          --model NAME           model to load first; requests may use others (default: zipvoice)
          --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)

        Synthesis options:
          -r, --reference FILE   reference mono WAV file (required)
          --reference-text TEXT  exact transcript of the reference WAV (required)
          -o, --output FILE      save to a WAV file (default: output.wav unless --play)
          -p, --play             play through the default speaker
          --text TEXT            text to synthesize (alternative to positional text)
          --model NAME           zipvoice: fast, Chinese and English; or m5: also German,
                                 French, Japanese and Korean (default: zipvoice)
          --model-dir DIR        model directory used without a daemon
          --steps N              flow-matching steps, zipvoice only (default: 4)
          --speed NUMBER         speech speed, zipvoice only (default: 1.0)
          --min-chars N          minimum characters per sentence chunk (default: 10)
          --seed N               random seed; the same seed repeats a result (default: 42)
          --socket PATH          Unix socket used to find an isay daemon
          --no-daemon            never use a running daemon

        Examples:
          isay setup
          isay record -o reference.wav
          isay record -o reference.wav --duration 10s
          isay serve
          isay -r reference.wav --reference-text "参考音频的准确转录" \\
            -o greeting.wav "你好，这是由 isay 生成的语音。"

        """

    private let version: String
    private let cancellation: Cancellation
    private let output: (String) -> Void
    private let diagnostics: (String) -> Void

    public init(
        version: String, cancellation: Cancellation, output: @escaping (String) -> Void,
        diagnostics: @escaping (String) -> Void
    ) {
        self.version = version
        self.cancellation = cancellation
        self.output = output
        self.diagnostics = diagnostics
    }

    /// Runs one command and returns the process exit code.
    public func run(_ arguments: [String]) -> Int32 {
        guard let command = arguments.first else {
            diagnostics(Self.usage)
            return 2
        }
        let rest = Array(arguments.dropFirst())
        do {
            switch command {
            case "help", "-h", "--help", "-help": output(Self.usage)
            case "version", "--version", "-version": output("isay \(version)")
            case "setup": try setUp(rest)
            case "record": try record(rest)
            case "serve": try serve(rest)
            case "synthesize", "say": try synthesize(rest)
            default: try synthesize(arguments)
            }
            return 0
        } catch is HelpRequested {
            output(Self.usage)
            return 0
        } catch is CancellationError {
            diagnostics("isay: cancelled")
        } catch {
            diagnostics("isay: \((error as? IsayError)?.description ?? error.localizedDescription)")
        }
        return 1
    }

    private func setUp(_ arguments: [String]) throws {
        let options = try ParsedOptions(arguments, values: ["model", "model-dir"], flags: ["force"])
        guard options.positional.isEmpty else { throw IsayError("setup accepts no positional arguments") }
        // An interrupted download leaves nothing behind that a later run would trust.
        try Setup(
            root: SharedOptions.modelDirectory(options), model: try SharedOptions.model(options),
            force: try options.flag("force"), cancellation: cancellation, report: output
        ).run()
    }

    private func serve(_ arguments: [String]) throws {
        let options = try ParsedOptions(
            arguments, values: SharedOptions.values.union(["socket"]), flags: SharedOptions.flags)
        guard options.positional.isEmpty else { throw IsayError("serve accepts no positional arguments") }
        try SharedOptions.checkObsolete(options, warn: diagnostics)
        let path = try SharedOptions.socketPath(options)
        let engine = try Engine(
            root: SharedOptions.modelDirectory(options), model: SharedOptions.model(options))
        try DaemonServer(path: path, generator: engine, cancellation: cancellation, log: output).run()
    }

    private func synthesize(_ arguments: [String]) throws {
        let options = try SynthesisOptions(arguments, warn: diagnostics)
        let destination: URL
        if let path = options.output {
            destination = URL(fileURLWithPath: path)
            try FileManager.default.createDirectory(
                at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        } else {
            destination = FileManager.default.temporaryDirectory
                .appendingPathComponent("isay-\(UUID().uuidString).wav")
        }
        defer { if options.output == nil { try? FileManager.default.removeItem(at: destination) } }

        let request = GenerationRequest(
            model: options.model, text: options.text, reference: URL(fileURLWithPath: options.reference).path,
            referenceText: options.referenceText, output: destination.path, steps: options.steps,
            speed: options.speed, minChars: options.minChars, seed: options.seed)
        let result = try generate(request, options)

        let summary = String(
            format: "generated in %.2fs, RTF %.3f", result.elapsedSeconds,
            result.elapsedSeconds / result.durationSeconds)
        let audio = String(format: "%.2fs audio", result.durationSeconds)
        diagnostics(
            options.output.map { "Saved \($0) (\(audio), \(summary))" } ?? "Generated \(audio) (\(summary))")
        if options.play {
            diagnostics("Playing through the default speaker…")
            try Player.play(destination, cancellation: cancellation)
            diagnostics("Playback finished")
        }
    }

    private func generate(_ request: GenerationRequest, _ options: SynthesisOptions) throws -> GenerationResult {
        if options.useDaemon {
            switch try DaemonClient.generate(request, path: options.socketPath, cancellation: cancellation) {
            case .finished(let result):
                diagnostics("Used isay daemon at \(options.socketPath)")
                return result
            case .unavailable(let reason):
                if let reason { diagnostics("isay daemon unavailable (\(reason)); generating locally") }
            }
        }
        let engine = try Engine(root: options.modelDirectory, model: options.model)
        return try engine.generate(
            request, progress: diagnostics, isCancelled: { [cancellation] in cancellation.isCancelled })
    }

    private func record(_ arguments: [String]) throws {
        let options = try RecordingOptions(arguments, isInteractive: isatty(STDIN_FILENO) == 1)
        let path = options.output.path
        let directory = options.output.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var info = stat()
        if lstat(path, &info) == 0 {
            guard options.force else {
                throw IsayError("output already exists: \(path) (use --force to replace it)")
            }
            guard info.st_mode & S_IFMT == S_IFREG else {
                throw IsayError("refusing to replace non-regular output: \(path)")
            }
        }
        let temporary = directory.appendingPathComponent(".isay-recording-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: temporary) }

        let recorder = try Recorder(url: temporary, sampleRate: options.sampleRate, channels: options.channels)
        let started = Date()
        output(
            "Recording from the default microphone (\(options.sampleRate) Hz, \(options.channels) channel, 16-bit PCM)…")
        if let duration = options.duration {
            output(String(format: "Recording for %gs; press Ctrl-C to stop early.", duration))
            _ = cancellation.wait(timeout: duration)
        } else {
            output("Press Enter or Ctrl-C to stop recording.")
            _ = cancellation.wait(for: STDIN_FILENO)
        }
        recorder.stop()
        let elapsed = Date().timeIntervalSince(started)
        let header = try FileHandle(forReadingFrom: temporary).read(upToCount: 12) ?? Data()
        guard header.count == 12, header.prefix(4) == Data("RIFF".utf8), header.suffix(4) == Data("WAVE".utf8)
        else { throw IsayError("AVFoundation produced an invalid WAV file") }
        guard rename(temporary.path, path) == 0 else {
            throw IsayError("cannot write \(path): \(String(cString: strerror(errno)))")
        }
        output(String(format: "Saved %@ (recorded for %.2fs)", path, elapsed))
    }
}

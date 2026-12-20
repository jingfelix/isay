import XCTest

@testable import IsayCore

final class OptionsTests: XCTestCase {
    private var reference = ""

    override func setUpWithError() throws {
        let url = try temporaryDirectory().appendingPathComponent("reference.wav")
        try Data("wav".utf8).write(to: url)
        reference = url.path
    }

    func testDefaults() throws {
        let options = try SynthesisOptions(["-r", reference, "--reference-text", "参考", "你好", "世界"])
        XCTAssertEqual(options.text, "你好 世界")
        XCTAssertEqual(options.output, "output.wav")
        XCTAssertEqual(options.steps, 4)
        XCTAssertEqual(options.speed, 1)
        XCTAssertEqual(options.minChars, 10)
        XCTAssertEqual(options.seed, 42)
        XCTAssertTrue(options.useDaemon)
    }

    func testAliasesEqualsAndSingleDash() throws {
        let options = try SynthesisOptions([
            "-reference=\(reference)", "-reference-text", "a=b", "-o=x.wav", "--speed=1.5", "--steps", "8",
            "--no-daemon", "--socket", "/tmp/s.sock", "--model-dir", "/m", "--", "-text",
        ])
        XCTAssertEqual(options.referenceText, "a=b")
        XCTAssertEqual(options.output, "x.wav")
        XCTAssertEqual(options.speed, 1.5)
        XCTAssertEqual(options.steps, 8)
        XCTAssertEqual(options.text, "-text")
        XCTAssertEqual(options.socketPath, "/tmp/s.sock")
        XCTAssertEqual(options.modelDirectory.path, "/m")
        XCTAssertFalse(options.useDaemon)
    }

    func testModels() throws {
        let base = ["-r", reference, "--reference-text", "参考"]
        XCTAssertEqual(try SynthesisOptions(base + ["你好"]).model, .zipvoice)
        XCTAssertEqual(try SynthesisOptions(base + ["--model", "m5", "你好"]).model, .m5)
        XCTAssertEqual(try SynthesisOptions(base + ["--model=zipvoice", "--steps", "8", "你好"]).steps, 8)
        for arguments in [["--model", "other"], ["--model", "m5", "--steps", "8"], ["--model", "m5", "--speed", "1"]] {
            XCTAssertThrowsError(try SynthesisOptions(base + arguments + ["你好"]), "\(arguments)")
        }
    }

    func testPlayKeepsNoFileUnlessAsked() throws {
        let base = ["-r", reference, "--reference-text", "参考", "-p"]
        XCTAssertNil(try SynthesisOptions(base + ["你好"]).output)
        XCTAssertEqual(try SynthesisOptions(base + ["-o", "a.wav", "你好"]).output, "a.wav")
    }

    func testRejectsInvalidSynthesisOptions() {
        XCTAssertThrowsError(try SynthesisOptions(["你好"]))
        XCTAssertThrowsError(try SynthesisOptions(["-r", reference, "你好"]))
        XCTAssertThrowsError(try SynthesisOptions(["-r", "/missing.wav", "--reference-text", "参考", "你好"]))
        let invalid: [[String]] = [
            [], ["--text", "a", "b"], ["--steps", "0", "你好"], ["--speed", "0", "你好"], ["--speed", "nan", "你好"],
            ["--min-chars", "0", "你好"], ["--seed", "-1", "你好"], ["-o", "", "你好"], ["--unknown", "你好"],
            ["--provider", "cuda", "你好"], ["--steps"],
        ]
        for arguments in invalid {
            let all = ["-r", reference, "--reference-text", "参考"] + arguments
            XCTAssertThrowsError(try SynthesisOptions(all), "\(arguments)")
        }
    }

    func testObsoleteOptionsStillWork() throws {
        var warnings: [String] = []
        _ = try SynthesisOptions(
            ["-r", reference, "--reference-text", "参考", "--provider", "mps", "--threads", "2", "你好"]
        ) { warnings.append($0) }
        XCTAssertEqual(warnings, ["isay: --threads no longer has any effect"])
    }

    func testRecordingOptions() throws {
        let options = try RecordingOptions(
            ["-o", "a.WAV", "--duration", "1m30.5s", "--channels", "2", "--force"], isInteractive: false)
        XCTAssertEqual(options.duration, 90.5)
        XCTAssertEqual(options.sampleRate, 48000)
        XCTAssertEqual(options.channels, 2)
        XCTAssertTrue(options.force)
        XCTAssertNil(try RecordingOptions(["-o", "a.wav"], isInteractive: true).duration)
        let invalid: [[String]] = [
            [], ["-o", "a.mp3"], ["-o", "a.wav", "--sample-rate", "7999"], ["-o", "a.wav", "--channels", "3"],
            ["-o", "a.wav", "--duration", "10"], ["-o", "a.wav", "--duration", "-1s"], ["-o", "a.wav", "extra"],
        ]
        for arguments in invalid {
            XCTAssertThrowsError(try RecordingOptions(arguments, isInteractive: true), "\(arguments)")
        }
        XCTAssertThrowsError(try RecordingOptions(["-o", "a.wav"], isInteractive: false))
    }

    func testExitCodesAndStreams() {
        var output = ""
        var diagnostics = ""
        let tool = CommandLineTool(
            version: "1.2", cancellation: Cancellation(), output: { output += $0 }, diagnostics: { diagnostics += $0 })
        XCTAssertEqual(tool.run([]), 2)
        XCTAssertTrue(diagnostics.contains("Usage:"))
        XCTAssertEqual(tool.run(["version"]), 0)
        XCTAssertEqual(output, "isay 1.2")
        XCTAssertEqual(tool.run(["serve", "--help"]), 0)
        XCTAssertTrue(output.contains("Usage:"))
        XCTAssertEqual(tool.run(["你好"]), 1)
        XCTAssertTrue(diagnostics.hasSuffix("isay: --reference is required"))
    }
}

extension XCTestCase {
    func temporaryDirectory() throws -> URL {
        // Kept short: socket paths are limited to 103 bytes.
        let url = URL(fileURLWithPath: "/tmp/isay-test-\(UUID().uuidString.prefix(8))")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }
}

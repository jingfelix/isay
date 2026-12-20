import XCTest

@testable import IsayCore

private final class FakeGenerator: SpeechGenerator {
    var requests: [GenerationRequest] = []
    var waitsForCancellation = false
    let cancelled = XCTestExpectation(description: "cancelled")

    func generate(
        _ request: GenerationRequest, progress: @escaping (String) -> Void,
        isCancelled: @escaping () -> Bool
    ) throws -> GenerationResult {
        requests.append(request)
        if request.text == "fail" { throw IsayError("bad text") }
        if waitsForCancellation {
            for _ in 0..<500 where !isCancelled() { usleep(10_000) }
            if isCancelled() { cancelled.fulfill() }
            throw CancellationError()
        }
        return GenerationResult(sampleCount: 24000, durationSeconds: 1, elapsedSeconds: 0.5)
    }
}

final class DaemonTests: XCTestCase {
    private var path = ""
    private let request = GenerationRequest(
        model: .m5, text: "你好/世界\n", reference: "/r.wav", referenceText: "参考", output: "/o.wav", seed: .max)

    override func setUpWithError() throws {
        path = try temporaryDirectory().appendingPathComponent("run/isay.sock").path
    }

    /// Runs a server for the duration of `body`.
    private func withServer(_ generator: SpeechGenerator, _ body: () throws -> Void) throws {
        let cancellation = Cancellation()
        let (ready, stopped) = (expectation(description: "ready"), expectation(description: "stopped"))
        let server = DaemonServer(path: path, generator: generator, cancellation: cancellation, log: { _ in })
        Thread.detachNewThread {
            do { try server.run { ready.fulfill() } } catch { XCTFail("\(error)") }
            stopped.fulfill()
        }
        wait(for: [ready], timeout: 5)
        defer {
            cancellation.cancel()
            wait(for: [stopped], timeout: 5)
            XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        }
        try body()
    }

    private func send() throws -> DaemonClient.Outcome {
        try DaemonClient.generate(request, path: path, cancellation: Cancellation())
    }

    func testRoundTrip() throws {
        let generator = FakeGenerator()
        try withServer(generator) {
            for _ in 0..<2 {
                guard case .finished(let result) = try send() else { return XCTFail("no result") }
                XCTAssertEqual(result.sampleCount, 24000)
            }
            XCTAssertEqual(generator.requests, [request, request])
            var info = stat()
            XCTAssertEqual(stat(path, &info), 0)
            XCTAssertEqual(info.st_mode & 0o777, 0o600)
            XCTAssertThrowsError(try DaemonServer.removeStaleSocket(at: path), "a live daemon was replaced")
            var failing = request
            failing.text = "fail"
            XCTAssertThrowsError(
                try DaemonClient.generate(failing, path: path, cancellation: Cancellation())
            ) { XCTAssertEqual("\($0)", "bad text") }
        }
    }

    func testRejectsOlderClients() throws {
        let generator = FakeGenerator()
        try withServer(generator) {
            // Version 3 requests name no model.
            for version in [2, 3] {
                let socket = try UnixSocket()
                try socket.connect(to: path)
                try socket.writeLine(Data(#"{"version":\#(version),"generation":{"text":"x"}}"#.utf8))
                let line = try XCTUnwrap(socket.readLine(limit: 1000, timeout: 5, cancellation: Cancellation()))
                XCTAssertTrue(String(decoding: line, as: UTF8.self).contains("protocol version mismatch"))
            }
            XCTAssertTrue(generator.requests.isEmpty)
        }
    }

    func testDisconnectCancelsSynthesis() throws {
        let generator = FakeGenerator()
        generator.waitsForCancellation = true
        try withServer(generator) {
            var socket: UnixSocket? = try UnixSocket()
            try socket!.connect(to: path)
            try socket!.writeLine(JSONEncoder().encode(DaemonProtocol.Request(generation: request)))
            usleep(50_000)
            socket = nil
            wait(for: [generator.cancelled], timeout: 5)
        }
    }

    func testMissingAndStaleSockets() throws {
        guard case .unavailable(nil) = try send() else { return XCTFail("expected no daemon") }
        try FileManager.default.createDirectory(
            at: URL(fileURLWithPath: path).deletingLastPathComponent(), withIntermediateDirectories: true)
        try UnixSocket().bind(to: path)  // Closed at once, which leaves the file behind.
        guard case .unavailable(.some) = try send() else { return XCTFail("expected a stale socket") }
        try withServer(FakeGenerator()) {
            guard case .finished = try send() else { return XCTFail("no result") }
        }
    }

    func testRefusesToReplaceRegularFile() throws {
        path = try temporaryDirectory().appendingPathComponent("file").path
        try Data("keep".utf8).write(to: URL(fileURLWithPath: path))
        XCTAssertThrowsError(try DaemonServer.removeStaleSocket(at: path))
        XCTAssertEqual(try String(contentsOfFile: path, encoding: .utf8), "keep")
    }
}

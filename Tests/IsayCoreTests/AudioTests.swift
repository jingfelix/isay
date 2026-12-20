import XCTest

@testable import IsayCore

final class AudioTests: XCTestCase {
    func testWAVRoundTrip() throws {
        let url = try temporaryDirectory().appendingPathComponent("a.wav")
        let writer = try WAVWriter(url: url, sampleRate: 24000)
        try writer.write([0, 0.5, -0.5])
        try writer.write([1, -1, 2])
        try writer.finish()
        XCTAssertEqual(writer.sampleCount, 6)
        XCTAssertEqual(try Data(contentsOf: url).count, 44 + 12)
        let recording = try WAVReader(url: url)
        XCTAssertEqual(recording.sampleRate, 24000)
        for (actual, expected) in zip(recording.samples, [0, 0.5, -0.5, 1, -1, 1] as [Float]) {
            XCTAssertEqual(actual, expected, accuracy: 1e-4)
        }
    }

    func testRejectsInvalidWAV() throws {
        let url = try temporaryDirectory().appendingPathComponent("a.wav")
        var stereo = Data("RIFF\0\0\0\0WAVEfmt ".utf8)
        stereo += [16, 0, 0, 0, 1, 0, 2, 0, 0x80, 0xBB, 0, 0, 0, 0, 0, 0, 4, 0, 16, 0]
        stereo += Data("data".utf8) + [4, 0, 0, 0, 1, 2, 3, 4]
        for data in [Data("not audio".utf8), Data("RIFF\0\0\0\0WAVE".utf8), stereo] {
            try data.write(to: url)
            XCTAssertThrowsError(try WAVReader(url: url))
        }
    }

    func testResamplingKeepsATone() {
        let tone = (0..<48000).map { sin(2 * Float.pi * 440 * Float($0) / 48000) }
        let result = AudioFeatures.resample(tone, from: 48000)
        XCTAssertEqual(result.count, 24000)
        for index in stride(from: 1000, to: 23000, by: 777) {
            XCTAssertEqual(result[index], sin(2 * Float.pi * 440 * Float(index) / 24000), accuracy: 2e-3)
        }
        XCTAssertEqual(AudioFeatures.resample([1, 2], from: 24000), [1, 2])
    }

    func testPlaybackAndItsCancellation() throws {
        let url = try temporaryDirectory().appendingPathComponent("silence.wav")
        let writer = try WAVWriter(url: url, sampleRate: 24000)
        try writer.write([Float](repeating: 0, count: 2400))
        try writer.finish()
        try Player.play(url, cancellation: Cancellation())
        let cancelled = Cancellation()
        cancelled.cancel()
        XCTAssertThrowsError(try Player.play(url, cancellation: cancelled)) {
            XCTAssertTrue($0 is CancellationError)
        }
        XCTAssertThrowsError(try Player.play(URL(fileURLWithPath: "/missing.wav"), cancellation: Cancellation()))
    }

    func testLogMelShape() throws {
        XCTAssertEqual(try AudioFeatures.logMel([Float](repeating: 0.1, count: 2560)).count, 10 * 100)
        XCTAssertThrowsError(try AudioFeatures.logMel([0.1, 0.2]))
    }

    func testInverseSTFTOfSilenceAndLength() {
        // Log magnitude -20 is effectively silent.
        let frame = [Float16](repeating: -20, count: 513) + [Float16](repeating: 0, count: 513)
        let samples = InverseSTFT.shared.samples(spectrum: frame + frame + frame, frames: 3)
        XCTAssertEqual(samples.count, 512)
        XCTAssertTrue(samples.allSatisfy { abs($0) < 1e-4 })
    }
}

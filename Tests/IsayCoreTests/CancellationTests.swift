import XCTest

@testable import IsayCore

final class CancellationTests: XCTestCase {
    func testTimeoutAndCancellation() {
        let cancellation = Cancellation()
        XCTAssertFalse(cancellation.isCancelled)
        XCTAssertEqual(cancellation.wait(timeout: 0.01), .timedOut)
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) { cancellation.cancel() }
        XCTAssertEqual(cancellation.wait(), .cancelled)
        XCTAssertTrue(cancellation.isCancelled)
    }

    /// `isay record` waits for Enter on a terminal.
    func testEnterOnATerminal() {
        var (primary, terminal): (Int32, Int32) = (-1, -1)
        XCTAssertEqual(openpty(&primary, &terminal, nil, nil, nil), 0)
        defer {
            close(primary)
            close(terminal)
        }
        let cancellation = Cancellation()
        XCTAssertEqual(cancellation.wait(for: terminal, timeout: 0.02), .timedOut)
        XCTAssertEqual(write(primary, "\n", 1), 1)
        XCTAssertEqual(cancellation.wait(for: terminal, timeout: 2), .ready)
    }
}

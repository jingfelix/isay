import Foundation

/// A one-way stop signal that blocking waits can observe.
///
/// It is a pipe: cancelling writes a byte, which is allowed inside a signal handler
/// and makes the read end ready for `poll` from then on.
public final class Cancellation {
    enum WaitResult { case ready, cancelled, timedOut }

    private let readEnd: Int32
    private let writeEnd: Int32

    public init() {
        var ends: [Int32] = [-1, -1]
        precondition(pipe(&ends) == 0, "cannot create a pipe")
        (readEnd, writeEnd) = (ends[0], ends[1])
    }

    deinit {
        close(readEnd)
        close(writeEnd)
    }

    public func cancel() { Self.signal(writeEnd) }

    public var isCancelled: Bool { wait(timeout: 0) == .cancelled }

    /// Cancelled by Ctrl-C or a termination request. Lives as long as the process.
    public static let onTermination: Cancellation = {
        let cancellation = Cancellation()
        terminationDescriptor = cancellation.writeEnd
        for number in [SIGINT, SIGTERM] {
            Darwin.signal(number) { _ in Cancellation.signal(terminationDescriptor) }
        }
        return cancellation
    }()

    private static func signal(_ descriptor: Int32) {
        var byte: UInt8 = 1
        _ = Darwin.write(descriptor, &byte, 1)
    }

    /// Wait until `descriptor` can be read, the timeout passes, or work is cancelled.
    func wait(for descriptor: Int32? = nil, timeout: TimeInterval? = nil) -> WaitResult {
        let deadline = timeout.map { Date().addingTimeInterval($0) }
        while true {
            // A negative descriptor is ignored by poll.
            var events = [
                pollfd(fd: readEnd, events: Int16(POLLIN), revents: 0),
                pollfd(fd: descriptor ?? -1, events: Int16(POLLIN), revents: 0),
            ]
            let remaining = deadline.map { max(0, min($0.timeIntervalSinceNow, 86400)) }
            let count = poll(&events, 2, remaining.map { Int32(($0 * 1000).rounded(.up)) } ?? -1)
            if count > 0 { return events[0].revents != 0 ? .cancelled : .ready }
            if count == 0, deadline!.timeIntervalSinceNow <= 0 { return .timedOut }
            if count < 0, errno != EINTR { return .cancelled }
        }
    }
}

private var terminationDescriptor: Int32 = -1

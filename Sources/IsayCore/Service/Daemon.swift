import Foundation

/// Messages between `isay` and `isay serve`: one JSON object and a newline each way.
enum DaemonProtocol {
    /// Versions 1 and 2 belong to the earlier ONNX and PyTorch daemons, and version 3
    /// to the time when there was only one model.
    static let version = 4
    static let maximumRequestSize = 1 << 20

    struct Request: Codable {
        var version = DaemonProtocol.version
        var generation: GenerationRequest
    }

    struct Response: Codable {
        var version = DaemonProtocol.version
        var result: GenerationResult?
        var error: String?
    }

    struct VersionOnly: Decodable { var version: Int }
}

/// Serves requests from a Unix socket, one at a time, with one loaded engine.
///
/// Everything runs on the calling thread: synthesis cannot overlap anyway, and
/// further clients simply wait in the socket's backlog.
struct DaemonServer {
    let path: String
    let generator: SpeechGenerator
    let cancellation: Cancellation
    let log: (String) -> Void

    func run(ready: () -> Void = {}) throws {
        let directory = URL(fileURLWithPath: path).deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try Self.removeStaleSocket(at: path)
        let listener = try UnixSocket()
        // Create the socket without access for other users from the start.
        let mask = umask(0o177)
        defer { umask(mask) }
        try listener.bind(to: path)
        umask(mask)
        defer { unlink(path) }
        log("isay daemon listening on \(path)")
        ready()

        while cancellation.wait(for: listener.descriptor) == .ready {
            guard let connection = listener.accept() else { continue }
            autoreleasepool { handle(connection) }
        }
    }

    static func removeStaleSocket(at path: String) throws {
        var info = stat()
        guard lstat(path, &info) == 0 else { return }
        guard info.st_mode & S_IFMT == S_IFSOCK else {
            throw IsayError("refusing to replace non-socket path \(path)")
        }
        if (try? UnixSocket().connect(to: path)) != nil {
            throw IsayError("another isay daemon is already listening on \(path)")
        }
        guard unlink(path) == 0 else { throw IsayError("cannot remove stale socket \(path)") }
    }

    private func handle(_ connection: UnixSocket) {
        var response = DaemonProtocol.Response()
        do {
            guard
                let data = try connection.readLine(
                    limit: DaemonProtocol.maximumRequestSize, timeout: 5, cancellation: cancellation)
            else { return }  // For example another daemon checking whether this one is alive.
            let client = try JSONDecoder().decode(DaemonProtocol.VersionOnly.self, from: data).version
            guard client == DaemonProtocol.version else {
                throw IsayError(
                    "protocol version mismatch: client=\(client) server=\(DaemonProtocol.version)")
            }
            let request = try JSONDecoder().decode(DaemonProtocol.Request.self, from: data).generation
            try request.validate()
            response.result = try generator.generate(
                request, progress: log,
                isCancelled: { cancellation.isCancelled || connection.isClosedByPeer })
        } catch is CancellationError {
            response.error = "synthesis was cancelled"
        } catch {
            response.error = "\(error)"
        }
        if let error = response.error { log("Request failed: \(error)") }
        try? connection.writeLine(JSONEncoder().encode(response))
    }
}

enum DaemonClient {
    enum Outcome {
        case finished(GenerationResult)
        /// No daemon answered; the reason is nil when there is simply none running.
        case unavailable(String?)
    }

    static func generate(
        _ request: GenerationRequest, path: String, cancellation: Cancellation
    ) throws -> Outcome {
        var info = stat()
        guard lstat(path, &info) == 0 else { return .unavailable(nil) }
        guard info.st_mode & S_IFMT == S_IFSOCK else {
            return .unavailable("\(path) is not a socket")
        }
        let connection: UnixSocket
        do {
            connection = try UnixSocket()
            try connection.connect(to: path)
        } catch { return .unavailable("\(error)") }

        try connection.writeLine(JSONEncoder().encode(DaemonProtocol.Request(generation: request)))
        guard
            let data = try connection.readLine(
                limit: DaemonProtocol.maximumRequestSize, timeout: nil, cancellation: cancellation)
        else { throw IsayError("the daemon closed the connection") }
        let server = try JSONDecoder().decode(DaemonProtocol.VersionOnly.self, from: data).version
        guard server == DaemonProtocol.version else {
            throw IsayError(
                "daemon protocol version mismatch: client=\(DaemonProtocol.version) server=\(server); restart `isay serve`")
        }
        let response = try JSONDecoder().decode(DaemonProtocol.Response.self, from: data)
        if let error = response.error { throw IsayError(error) }
        guard let result = response.result else { throw IsayError("the daemon sent an empty response") }
        return .finished(result)
    }
}

/// A stream socket in the file system namespace, closed when released.
final class UnixSocket {
    let descriptor: Int32

    init() throws {
        descriptor = socket(AF_UNIX, SOCK_STREAM, 0)
        guard descriptor >= 0 else { throw Self.error("cannot create a socket") }
        configure()
    }

    private init(descriptor: Int32) {
        self.descriptor = descriptor
        configure()
    }

    deinit { close(descriptor) }

    /// Report a closed peer as an error from `write` instead of ending the process.
    private func configure() {
        var enabled: Int32 = 1
        setsockopt(
            descriptor, SOL_SOCKET, SO_NOSIGPIPE, &enabled, socklen_t(MemoryLayout<Int32>.size))
    }

    func bind(to path: String) throws {
        let status = try Self.withAddress(path) { Darwin.bind(descriptor, $0, $1) }
        guard status == 0, listen(descriptor, 16) == 0 else { throw Self.error("cannot listen on \(path)") }
    }

    func connect(to path: String) throws {
        let status = try Self.withAddress(path) { Darwin.connect(descriptor, $0, $1) }
        guard status == 0 else { throw Self.error("cannot connect to \(path)") }
    }

    func accept() -> UnixSocket? {
        let connection = Darwin.accept(descriptor, nil, nil)
        return connection >= 0 ? UnixSocket(descriptor: connection) : nil
    }

    var isClosedByPeer: Bool {
        var byte: UInt8 = 0
        let count = recv(descriptor, &byte, 1, MSG_PEEK | MSG_DONTWAIT)
        return count == 0 || (count < 0 && errno != EAGAIN && errno != EINTR)
    }

    func writeLine(_ data: Data) throws {
        let line = data + [UInt8(ascii: "\n")]
        try line.withUnsafeBytes { bytes in
            var sent = 0
            while sent < bytes.count {
                let count = write(descriptor, bytes.baseAddress! + sent, bytes.count - sent)
                if count < 0, errno == EINTR { continue }
                guard count > 0 else { throw Self.error("cannot send a message") }
                sent += count
            }
        }
    }

    /// The next line, or nil when the peer closes the connection without sending anything.
    func readLine(limit: Int, timeout: TimeInterval?, cancellation: Cancellation) throws -> Data? {
        let deadline = timeout.map { Date().addingTimeInterval($0) }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 65536)
        while true {
            switch cancellation.wait(for: descriptor, timeout: deadline?.timeIntervalSinceNow) {
            case .cancelled: throw CancellationError()
            case .timedOut: throw IsayError("no message arrived in time")
            case .ready: break
            }
            let count = read(descriptor, &buffer, buffer.count)
            if count < 0, errno == EINTR { continue }
            guard count >= 0 else { throw Self.error("cannot read a message") }
            if count == 0 {
                if data.isEmpty { return nil }
                throw IsayError("the message is incomplete")
            }
            if let end = buffer[..<count].firstIndex(of: UInt8(ascii: "\n")) {
                return data + buffer[..<end]
            }
            data.append(contentsOf: buffer[..<count])
            guard data.count <= limit else { throw IsayError("the message is too long") }
        }
    }

    private static func withAddress(
        _ path: String, _ body: (UnsafePointer<sockaddr>, socklen_t) -> Int32
    ) throws -> Int32 {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else {
            throw IsayError("socket path is too long: \(path)")
        }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                body($0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
    }

    private static func error(_ message: String) -> IsayError {
        IsayError("\(message): \(String(cString: strerror(errno)))")
    }
}

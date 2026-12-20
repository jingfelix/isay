import Foundation

public struct IsayError: LocalizedError, CustomStringConvertible {
    public let description: String
    public init(_ description: String) { self.description = description }
    public var errorDescription: String? { description }
}

/// A whole file mapped read-only. The length is rounded up to a page boundary,
/// which Metal requires to use the pages as a buffer without copying them.
final class MappedFile {
    let base: UnsafeMutableRawPointer
    let count: Int
    let mappedCount: Int

    init(url: URL) throws {
        let descriptor = open(url.path, O_RDONLY)
        guard descriptor >= 0 else {
            throw IsayError("cannot open \(url.path): \(String(cString: strerror(errno)))")
        }
        defer { close(descriptor) }
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_size > 0 else {
            throw IsayError("\(url.path) is empty")
        }
        count = Int(info.st_size)
        let page = Int(getpagesize())
        mappedCount = (count + page - 1) / page * page
        guard let base = mmap(nil, mappedCount, PROT_READ, MAP_PRIVATE, descriptor, 0), base != MAP_FAILED
        else { throw IsayError("cannot map \(url.path): \(String(cString: strerror(errno)))") }
        self.base = base
    }

    deinit { munmap(base, mappedCount) }

    func load<T>(_ type: T.Type, at offset: Int) -> T {
        base.loadUnaligned(fromByteOffset: offset, as: type)
    }
}

public enum ProcessMemory {
    /// Current and lifetime peak physical footprint and current resident size, in bytes.
    public static func usage() -> (footprint: UInt64, peakFootprint: UInt64, resident: UInt64) {
        var info = rusage_info_v4()
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0)
            }
        }
        guard status == 0 else { return (0, 0, 0) }
        return (info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint, info.ri_resident_size)
    }
}

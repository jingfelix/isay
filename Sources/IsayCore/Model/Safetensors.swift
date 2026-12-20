import Foundation

/// The directory of a mapped safetensors file.
struct SafetensorsFile {
    struct Entry {
        let type: String
        let shape: [Int]
        /// From the start of the file.
        let offset: Int
        var count: Int { shape.reduce(1, *) }
    }

    let file: MappedFile
    let entries: [String: Entry]

    private static let sizes = ["F16": 2, "BF16": 2, "F32": 4]

    init(url: URL) throws {
        let invalid = IsayError("\(url.path) is not a valid weight file; run `isay setup --force`")
        let file = try MappedFile(url: url)
        guard file.count > 8 else { throw invalid }
        let headerCount = Int(clamping: file.load(UInt64.self, at: 0))
        guard headerCount > 0, headerCount < file.count - 8,
            let header = try? JSONSerialization.jsonObject(with: Data(bytes: file.base + 8, count: headerCount)),
            let values = header as? [String: Any]
        else { throw invalid }
        var entries: [String: Entry] = [:]
        for (name, value) in values where name != "__metadata__" {
            guard let value = value as? [String: Any], let type = value["dtype"] as? String,
                let size = Self.sizes[type], let shape = value["shape"] as? [Int],
                let offsets = value["data_offsets"] as? [Int], offsets.count == 2, offsets[0] >= 0,
                offsets[1] - offsets[0] == shape.reduce(size, *), 8 + headerCount + offsets[1] <= file.count,
                (8 + headerCount + offsets[0]) % size == 0
            else { throw invalid }
            entries[name] = Entry(type: type, shape: shape, offset: 8 + headerCount + offsets[0])
        }
        self.file = file
        self.entries = entries
    }
}

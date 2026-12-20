import Foundation
import MLX

/// Half-precision model weights that the GPU reads straight from a mapped file.
///
/// The file is ordinary safetensors whose data section starts on a page boundary.
/// Nothing is copied to the heap: the pages stay clean and file-backed, so macOS
/// can drop them under memory pressure and read them again later.
package struct Weights {
    private let tensors: [String: MLXArray]
    /// Size of the mapping, which MLX counts as memory in use.
    let byteCount: Int

    package init(url: URL) throws {
        let contents = try SafetensorsFile(url: url)
        let file = contents.file
        // One array covers the whole file; every tensor is a view into it.
        let whole = MLXArray(rawPointer: file.base, [file.mappedCount / 2], dtype: .float16) {
            withExtendedLifetime(file) {}
        }
        tensors = try contents.entries.mapValues { entry in
            guard entry.type == "F16" else {
                throw IsayError("\(url.path) is not in half precision; run `isay setup --force`")
            }
            return whole[(entry.offset / 2)..<(entry.offset / 2 + entry.count)].reshaped(entry.shape)
        }
        eval(Array(tensors.values))
        byteCount = file.mappedCount
    }

    func callAsFunction(_ name: String) throws -> MLXArray {
        guard let tensor = tensors[name] else { throw IsayError("weight \(name) is missing") }
        return tensor
    }

    func has(_ name: String) -> Bool { tensors[name] != nil }
}

/// A large embedding table of which every text needs only a few rows. They are copied
/// by the CPU, so the rest of the file never has to be in memory.
package struct EmbeddingTable {
    private let file: MappedFile
    private let entry: SafetensorsFile.Entry

    package init(url: URL) throws {
        let contents = try SafetensorsFile(url: url)
        guard contents.entries.count == 1, let entry = contents.entries.values.first,
            entry.type == "F16", entry.shape.count == 2
        else { throw IsayError("\(url.path) is not an embedding table; run `isay setup --force`") }
        (file, self.entry) = (contents.file, entry)
    }

    /// Embeddings shaped [identifiers, channels].
    package func callAsFunction(_ identifiers: [Int32]) -> MLXArray {
        let channels = entry.shape[1]
        var rows = Data(capacity: identifiers.count * channels * 2)
        for identifier in identifiers {
            precondition((0..<entry.shape[0]).contains(Int(identifier)))
            rows.append(
                Data(bytes: file.base + entry.offset + Int(identifier) * channels * 2, count: channels * 2))
        }
        return MLXArray(rows, [identifiers.count, channels], type: Float16.self)
    }
}

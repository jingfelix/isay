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
        let file = try MappedFile(url: url)
        let invalid = IsayError("\(url.path) is not a valid weight file; run `isay setup --force`")
        guard file.count > 8 else { throw invalid }
        let headerCount = Int(file.load(UInt64.self, at: 0))
        guard headerCount > 0, headerCount < file.count - 8 else { throw invalid }
        let header = Data(bytes: file.base + 8, count: headerCount)
        guard let entries = try JSONSerialization.jsonObject(with: header) as? [String: Any] else {
            throw invalid
        }
        let dataStart = 8 + headerCount

        // One array covers the whole file; every tensor is a view into it.
        let whole = MLXArray(rawPointer: file.base, [file.mappedCount / 2], dtype: .float16) {
            withExtendedLifetime(file) {}
        }
        var tensors: [String: MLXArray] = [:]
        for (name, value) in entries where name != "__metadata__" {
            guard let entry = value as? [String: Any], entry["dtype"] as? String == "F16",
                let shape = entry["shape"] as? [Int], let offsets = entry["data_offsets"] as? [Int],
                offsets.count == 2, dataStart + offsets[1] <= file.count,
                offsets[1] - offsets[0] == shape.reduce(2, *)
            else { throw invalid }
            let start = (dataStart + offsets[0]) / 2
            tensors[name] = whole[start..<(start + shape.reduce(1, *))].reshaped(shape)
        }
        eval(Array(tensors.values))
        self.tensors = tensors
        byteCount = file.mappedCount
    }

    func callAsFunction(_ name: String) throws -> MLXArray {
        guard let tensor = tensors[name] else { throw IsayError("weight \(name) is missing") }
        return tensor
    }

    func has(_ name: String) -> Bool { tensors[name] != nil }
}

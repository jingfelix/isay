import Foundation

/// A floating-point tensor stored somewhere in a mapped checkpoint file.
struct StoredTensor {
    let shape: [Int]
    let values: UnsafeBufferPointer<Float>
}

/// Reads a PyTorch `state_dict` checkpoint without Python.
///
/// The file is an uncompressed ZIP whose `data.pkl` describes tensors kept in
/// separate entries. Only the pickle instructions such a dictionary uses are
/// understood, and no class is ever instantiated, so nothing in it can run code.
struct TorchCheckpoint {
    let tensors: [String: StoredTensor]
    private let file: MappedFile

    init(url: URL) throws {
        file = try MappedFile(url: url)
        let entries = try Self.entries(of: file)
        guard let (name, range) = entries.first(where: { $0.key.hasSuffix("/data.pkl") }) else {
            throw IsayError("\(url.path) is not a PyTorch checkpoint")
        }
        let prefix = name.dropLast("data.pkl".count)
        var reader = PickleReader(
            bytes: UnsafeRawBufferPointer(start: file.base + range.lowerBound, count: range.count))
        guard case .dictionary(let values) = try reader.read() else {
            throw IsayError("\(url.path) does not contain a state dictionary")
        }
        var tensors: [String: StoredTensor] = [:]
        for (name, value) in values {
            guard case .tensor(let storage, let offset, let shape) = value else { continue }
            let count = shape.reduce(1, *)
            guard let data = entries["\(prefix)data/\(storage)"],
                (offset + count) * 4 <= data.count, data.lowerBound % 4 == 0
            else { throw IsayError("tensor \(name) is missing or misaligned") }
            let start = (file.base + data.lowerBound).assumingMemoryBound(to: Float.self) + offset
            tensors[name] = StoredTensor(
                shape: shape, values: UnsafeBufferPointer(start: start, count: count))
        }
        self.tensors = tensors
    }

    /// Byte ranges of the stored ZIP entries.
    private static func entries(of file: MappedFile) throws -> [String: Range<Int>] {
        let invalid = IsayError("the checkpoint is not a valid ZIP archive")
        let searchStart = max(0, file.count - 65_557)
        guard
            let end = stride(from: file.count - 22, through: searchStart, by: -1)
                .first(where: { file.load(UInt32.self, at: $0) == 0x0605_4B50 })
        else { throw invalid }
        var offset = Int(file.load(UInt32.self, at: end + 16))
        var result: [String: Range<Int>] = [:]
        for _ in 0..<Int(file.load(UInt16.self, at: end + 10)) {
            guard offset + 46 <= file.count, file.load(UInt32.self, at: offset) == 0x0201_4B50,
                file.load(UInt16.self, at: offset + 10) == 0
            else { throw invalid }
            let size = Int(file.load(UInt32.self, at: offset + 24))
            let nameCount = Int(file.load(UInt16.self, at: offset + 28))
            let skipped =
                Int(file.load(UInt16.self, at: offset + 30)) + Int(file.load(UInt16.self, at: offset + 32))
            let local = Int(file.load(UInt32.self, at: offset + 42))
            guard local + 30 <= file.count else { throw invalid }
            let start =
                local + 30 + Int(file.load(UInt16.self, at: local + 26))
                + Int(file.load(UInt16.self, at: local + 28))
            guard start + size <= file.count else { throw invalid }
            let name = UnsafeRawBufferPointer(start: file.base + offset + 46, count: nameCount)
            result[String(decoding: name, as: UTF8.self)] = start..<(start + size)
            offset += 46 + nameCount + skipped
        }
        return result
    }
}

private struct PickleReader {
    indirect enum Value {
        case none
        case integer(Int)
        case text(String)
        case global(String)
        case tuple([Value])
        case storage(String)
        case tensor(storage: String, offset: Int, shape: [Int])
        case dictionary([(String, Value)])
    }

    let bytes: UnsafeRawBufferPointer
    private var position = 0
    private var stack: [Value] = []
    private var marks: [Int] = []
    private var memo: [Int: Value] = [:]

    init(bytes: UnsafeRawBufferPointer) { self.bytes = bytes }

    private static let invalid = IsayError("the checkpoint uses an unsupported format")

    mutating func read() throws -> Value {
        while true {
            let opcode = try integer(1)
            switch UInt8(opcode) {
            case 0x80: _ = try integer(1)  // PROTO
            case UInt8(ascii: "."): return try pop()
            case UInt8(ascii: "("): marks.append(stack.count)
            case UInt8(ascii: "N"): stack.append(.none)
            case 0x88, 0x89: stack.append(.integer(opcode == 0x88 ? 1 : 0))
            case UInt8(ascii: "K"): stack.append(.integer(try integer(1)))
            case UInt8(ascii: "M"): stack.append(.integer(try integer(2)))
            case UInt8(ascii: "J"):
                stack.append(.integer(Int(Int32(truncatingIfNeeded: try integer(4)))))
            case UInt8(ascii: "X"): stack.append(.text(try text(try integer(4))))
            case UInt8(ascii: "c"): stack.append(.global(try line() + "." + line()))
            case UInt8(ascii: "q"): memo[try integer(1)] = try top()
            case UInt8(ascii: "r"): memo[try integer(4)] = try top()
            case UInt8(ascii: "h"): stack.append(try recall(integer(1)))
            case UInt8(ascii: "j"): stack.append(try recall(integer(4)))
            case UInt8(ascii: ")"): stack.append(.tuple([]))
            case UInt8(ascii: "}"): stack.append(.dictionary([]))
            case 0x85, 0x86, 0x87: stack.append(.tuple(try popLast(opcode - 0x84)))
            case UInt8(ascii: "t"): stack.append(.tuple(try popToMark()))
            case UInt8(ascii: "Q"): stack.append(try storage(pop()))
            case UInt8(ascii: "R"): stack.append(try call(arguments: pop(), function: pop()))
            case UInt8(ascii: "s"): try setItems(popLast(2))
            case UInt8(ascii: "u"): try setItems(popToMark())
            case UInt8(ascii: "b"): _ = try pop()  // Attributes of the dictionary object.
            default: throw Self.invalid
            }
        }
    }

    private func storage(_ value: Value) throws -> Value {
        guard case .tuple(let items) = value, items.count >= 3,
            case .global("torch.FloatStorage") = items[1], case .text(let key) = items[2]
        else { throw Self.invalid }
        return .storage(key)
    }

    private func call(arguments: Value, function: Value) throws -> Value {
        guard case .global(let name) = function, case .tuple(let items) = arguments else {
            throw Self.invalid
        }
        switch name {
        case "collections.OrderedDict": return .dictionary([])
        case "torch._utils._rebuild_tensor_v2":
            guard items.count >= 4, case .storage(let key) = items[0],
                case .integer(let offset) = items[1], case .tuple(let shapeItems) = items[2],
                case .tuple(let strideItems) = items[3]
            else { throw Self.invalid }
            let shape = try shapeItems.map(Self.integer)
            var expected = 1
            for (size, stride) in zip(shape, try strideItems.map(Self.integer)).reversed() {
                guard size == 1 || stride == expected else { throw Self.invalid }
                expected *= size
            }
            return .tensor(storage: key, offset: offset, shape: shape)
        default: throw Self.invalid
        }
    }

    private static func integer(_ value: Value) throws -> Int {
        guard case .integer(let result) = value else { throw invalid }
        return result
    }

    private mutating func setItems(_ items: [Value]) throws {
        guard case .dictionary(var values) = try pop(), items.count % 2 == 0 else { throw Self.invalid }
        for index in stride(from: 0, to: items.count, by: 2) {
            guard case .text(let key) = items[index] else { throw Self.invalid }
            values.append((key, items[index + 1]))
        }
        stack.append(.dictionary(values))
    }

    // MARK: Stack and input

    private func top() throws -> Value {
        guard let value = stack.last else { throw Self.invalid }
        return value
    }

    private mutating func pop() throws -> Value {
        guard let value = stack.popLast() else { throw Self.invalid }
        return value
    }

    private mutating func popLast(_ count: Int) throws -> [Value] {
        guard stack.count >= count else { throw Self.invalid }
        defer { stack.removeLast(count) }
        return Array(stack.suffix(count))
    }

    private mutating func popToMark() throws -> [Value] {
        guard let mark = marks.popLast(), mark <= stack.count else { throw Self.invalid }
        return try popLast(stack.count - mark)
    }

    private func recall(_ index: Int) throws -> Value {
        guard let value = memo[index] else { throw Self.invalid }
        return value
    }

    private mutating func integer(_ count: Int) throws -> Int {
        guard position + count <= bytes.count else { throw Self.invalid }
        defer { position += count }
        return (0..<count).reduce(0) { $0 | Int(bytes[position + $1]) << (8 * $1) }
    }

    private mutating func text(_ count: Int) throws -> String {
        guard position + count <= bytes.count else { throw Self.invalid }
        defer { position += count }
        return String(decoding: bytes[position..<(position + count)], as: UTF8.self)
    }

    private mutating func line() throws -> String {
        guard let end = bytes[position...].firstIndex(of: UInt8(ascii: "\n")) else { throw Self.invalid }
        defer { position = end + 1 }
        return String(decoding: bytes[position..<end], as: UTF8.self)
    }
}

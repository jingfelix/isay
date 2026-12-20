import Foundation
import IsayCore

// Nothing else here: the command itself lives in IsayCore, where tests can reach it.
let tool = CommandLineTool(
    version: version, cancellation: .onTermination,
    output: { message in
        print(message)
        fflush(stdout)
    },
    diagnostics: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
exit(tool.run(Array(CommandLine.arguments.dropFirst())))

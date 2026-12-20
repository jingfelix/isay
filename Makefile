.PHONY: build bench test setup serve clean prepare

VERSION ?= $(shell git describe --always --dirty 2>/dev/null || echo dev)
DERIVED := .build/xcode
PRODUCTS := $(DERIVED)/Build/Products/Release
# `swift build` cannot compile the Metal shaders in MLX, so this needs Xcode.
XCODEBUILD := xcodebuild -destination 'platform=macOS,arch=arm64' -derivedDataPath $(DERIVED) \
	-skipMacroValidation -skipPackagePluginValidation -quiet

build: prepare
	$(XCODEBUILD) build -scheme isay -configuration Release
	mkdir -p bin
	rm -f bin/isay bin/mlx.metallib
	cp $(PRODUCTS)/isay bin/isay
	cp $(PRODUCTS)/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib bin/mlx.metallib

# Development tool: bin/isay-bench compare|symbols|measure|generate
bench: prepare
	$(XCODEBUILD) build -scheme isay-bench -configuration Release
	mkdir -p bin
	rm -f bin/isay-bench bin/mlx.metallib
	cp $(PRODUCTS)/isay-bench bin/isay-bench
	cp $(PRODUCTS)/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib bin/mlx.metallib

test: prepare
	$(XCODEBUILD) test -scheme isay-Package

setup: build
	./bin/isay setup

serve: build
	./bin/isay serve

clean:
	rm -rf bin $(DERIVED)

prepare:
	@sh scripts/fetch_espeak.sh
	@echo 'let version = "$(VERSION)"' | cmp -s - Sources/isay/Version.swift \
		|| echo 'let version = "$(VERSION)"' > Sources/isay/Version.swift

.PHONY: build test setup clean

VERSION ?= $(shell git describe --always --dirty 2>/dev/null || echo dev)

build:
	CGO_ENABLED=1 go build -ldflags "-X main.version=$(VERSION)" -o bin/isay ./cmd/isay

test:
	CGO_ENABLED=1 go test ./...

setup: build
	./bin/isay setup

clean:
	rm -rf bin

.PHONY: build test setup clean

build:
	CGO_ENABLED=1 go build -o bin/isay ./cmd/isay

test:
	CGO_ENABLED=1 go test ./...

setup: build
	./bin/isay setup

clean:
	rm -rf bin


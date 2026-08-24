package models

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveAndValidate(t *testing.T) {
	root := t.TempDir()
	paths := Resolve(root)
	if err := paths.Validate(); err == nil {
		t.Fatal("Validate() succeeded without model files")
	}

	for _, name := range []string{paths.Encoder, paths.Decoder, paths.Tokens, paths.Lexicon, paths.Vocoder} {
		if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, []byte("test"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(paths.DataDir, 0o755); err != nil {
		t.Fatal(err)
	}

	if err := paths.Validate(); err != nil {
		t.Fatalf("Validate() failed for complete model tree: %v", err)
	}
}

func TestCopyWithProgress(t *testing.T) {
	var destination, progress strings.Builder
	written, err := copyWithProgress(&destination, strings.NewReader("1234567890"), 10, &progress)
	if err != nil {
		t.Fatal(err)
	}
	if written != 10 || destination.String() != "1234567890" {
		t.Fatalf("unexpected copy result: written=%d destination=%q", written, destination.String())
	}
	if !strings.Contains(progress.String(), "100%") {
		t.Fatalf("progress did not reach 100%%: %q", progress.String())
	}
}

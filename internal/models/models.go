package models

import (
	"archive/tar"
	"bufio"
	"compress/bzip2"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	ZipVoiceDirName = "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
	VocoderName     = "vocos_24khz.onnx"

	zipVoiceURL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/" + ZipVoiceDirName + ".tar.bz2"
	vocoderURL  = "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/" + VocoderName
)

// Paths contains every model artifact needed by ZipVoice.
type Paths struct {
	Root    string
	Encoder string
	Decoder string
	Tokens  string
	DataDir string
	Lexicon string
	Vocoder string
}

func Resolve(root string) Paths {
	zipVoiceDir := filepath.Join(root, ZipVoiceDirName)
	return Paths{
		Root:    root,
		Encoder: filepath.Join(zipVoiceDir, "encoder.int8.onnx"),
		Decoder: filepath.Join(zipVoiceDir, "decoder.int8.onnx"),
		Tokens:  filepath.Join(zipVoiceDir, "tokens.txt"),
		DataDir: filepath.Join(zipVoiceDir, "espeak-ng-data"),
		Lexicon: filepath.Join(zipVoiceDir, "lexicon.txt"),
		Vocoder: filepath.Join(root, VocoderName),
	}
}

func (p Paths) Validate() error {
	requiredFiles := []string{p.Encoder, p.Decoder, p.Tokens, p.Lexicon, p.Vocoder}
	for _, name := range requiredFiles {
		info, err := os.Stat(name)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("missing model file %s", name)
			}
			return fmt.Errorf("inspect model file %s: %w", name, err)
		}
		if !info.Mode().IsRegular() || info.Size() == 0 {
			return fmt.Errorf("invalid model file %s", name)
		}
	}

	info, err := os.Stat(p.DataDir)
	if err != nil {
		return fmt.Errorf("missing model data directory %s: %w", p.DataDir, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("model data path is not a directory: %s", p.DataDir)
	}
	return nil
}

// Setup downloads and extracts all model artifacts into root. Existing valid
// artifacts are retained unless force is true.
func Setup(ctx context.Context, root string, force bool, output io.Writer) error {
	if err := os.MkdirAll(root, 0o755); err != nil {
		return fmt.Errorf("create model directory: %w", err)
	}

	paths := Resolve(root)
	if !force && paths.Validate() == nil {
		fmt.Fprintf(output, "Models are already ready in %s\n", root)
		return nil
	}

	if force || !zipVoiceReady(paths) {
		archivePath := filepath.Join(root, "."+ZipVoiceDirName+".tar.bz2.part")
		defer os.Remove(archivePath)
		fmt.Fprintln(output, "Downloading ZipVoice model…")
		if err := download(ctx, zipVoiceURL, archivePath, output); err != nil {
			return fmt.Errorf("download ZipVoice model: %w", err)
		}
		fmt.Fprintln(output, "Extracting ZipVoice model…")
		if err := extractTarBz2(archivePath, root); err != nil {
			return fmt.Errorf("extract ZipVoice model: %w", err)
		}
	}

	if force || !regularFile(paths.Vocoder) {
		partPath := paths.Vocoder + ".part"
		defer os.Remove(partPath)
		fmt.Fprintln(output, "Downloading 24 kHz vocoder…")
		if err := download(ctx, vocoderURL, partPath, output); err != nil {
			return fmt.Errorf("download vocoder: %w", err)
		}
		if err := os.Rename(partPath, paths.Vocoder); err != nil {
			return fmt.Errorf("install vocoder: %w", err)
		}
	}

	if err := paths.Validate(); err != nil {
		return fmt.Errorf("downloaded models failed validation: %w", err)
	}
	fmt.Fprintf(output, "Models are ready in %s\n", root)
	return nil
}

func zipVoiceReady(p Paths) bool {
	for _, name := range []string{p.Encoder, p.Decoder, p.Tokens, p.Lexicon} {
		if !regularFile(name) {
			return false
		}
	}
	info, err := os.Stat(p.DataDir)
	return err == nil && info.IsDir()
}

func regularFile(name string) bool {
	info, err := os.Stat(name)
	return err == nil && info.Mode().IsRegular() && info.Size() > 0
}

func download(ctx context.Context, sourceURL, destination string, output io.Writer) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, sourceURL, nil)
	if err != nil {
		return err
	}

	client := &http.Client{Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		ResponseHeaderTimeout: 30 * time.Second,
	}}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("server returned %s", resp.Status)
	}

	file, err := os.OpenFile(destination, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	ok := false
	defer func() {
		if !ok {
			file.Close()
			os.Remove(destination)
		}
	}()

	reader := bufio.NewReaderSize(resp.Body, 1024*1024)
	written, err := copyWithProgress(file, reader, resp.ContentLength, output)
	if err != nil {
		return err
	}
	if resp.ContentLength >= 0 && written != resp.ContentLength {
		return fmt.Errorf("incomplete download: received %d of %d bytes", written, resp.ContentLength)
	}
	if err := file.Sync(); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	ok = true
	return nil
}

func copyWithProgress(dst io.Writer, src io.Reader, total int64, output io.Writer) (int64, error) {
	buffer := make([]byte, 1024*1024)
	var written int64
	lastPercent := -1
	for {
		n, readErr := src.Read(buffer)
		if n > 0 {
			nw, writeErr := dst.Write(buffer[:n])
			written += int64(nw)
			if writeErr != nil {
				return written, writeErr
			}
			if nw != n {
				return written, io.ErrShortWrite
			}
			if total > 0 {
				percent := int(written * 100 / total)
				if percent == 100 || percent >= lastPercent+10 {
					fmt.Fprintf(output, "  %d%% (%s / %s)\n", percent, byteSize(written), byteSize(total))
					lastPercent = percent
				}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if total <= 0 {
					fmt.Fprintf(output, "  downloaded %s\n", byteSize(written))
				}
				return written, nil
			}
			return written, readErr
		}
	}
}

func byteSize(n int64) string {
	const mib = 1024 * 1024
	if n >= mib {
		return fmt.Sprintf("%.1f MiB", float64(n)/mib)
	}
	return fmt.Sprintf("%.1f KiB", float64(n)/1024)
}

func extractTarBz2(archivePath, destination string) error {
	file, err := os.Open(archivePath)
	if err != nil {
		return err
	}
	defer file.Close()

	cleanDestination, err := filepath.Abs(destination)
	if err != nil {
		return err
	}
	reader := tar.NewReader(bzip2.NewReader(bufio.NewReaderSize(file, 1024*1024)))
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}

		name := filepath.Clean(filepath.FromSlash(header.Name))
		if name == "." || filepath.IsAbs(name) || name == ".." || strings.HasPrefix(name, ".."+string(filepath.Separator)) {
			return fmt.Errorf("unsafe archive path %q", header.Name)
		}
		target := filepath.Join(cleanDestination, name)
		if target != cleanDestination && !strings.HasPrefix(target, cleanDestination+string(filepath.Separator)) {
			return fmt.Errorf("unsafe archive path %q", header.Name)
		}

		switch header.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg, tar.TypeRegA:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, os.FileMode(header.Mode)&0o777)
			if err != nil {
				return err
			}
			_, copyErr := io.Copy(out, reader)
			closeErr := out.Close()
			if copyErr != nil {
				return copyErr
			}
			if closeErr != nil {
				return closeErr
			}
		default:
			return fmt.Errorf("unsupported archive entry %q", header.Name)
		}
	}
}

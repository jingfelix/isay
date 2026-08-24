package app

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/jingfelix/isay/internal/models"
)

const daemonProtocolVersion = 1

type daemonRequest struct {
	Version    int               `json:"version"`
	Generation generationRequest `json:"generation"`
}

type daemonResponse struct {
	Version int              `json:"version"`
	Result  generationResult `json:"result"`
	Error   string           `json:"error,omitempty"`
}

type generator interface {
	Generate(context.Context, generationRequest, io.Writer) (generationResult, error)
}

func runServe(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	opts := synthOptions{
		modelDir: defaultModelDir(),
		provider: "auto",
		threads:  defaultThreads(),
	}
	socketPath := defaultSocketPath()
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&socketPath, "socket", socketPath, "Unix socket path")
	fs.StringVar(&opts.modelDir, "model-dir", opts.modelDir, "model directory")
	fs.StringVar(&opts.provider, "provider", opts.provider, "execution provider")
	fs.IntVar(&opts.threads, "threads", opts.threads, "inference threads")
	fs.BoolVar(&opts.debug, "debug", false, "enable sherpa-onnx debug logging")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("serve accepts no positional arguments")
	}
	if strings.TrimSpace(socketPath) == "" {
		return errors.New("--socket cannot be empty")
	}
	if opts.threads < 1 {
		return errors.New("--threads must be at least 1")
	}
	if err := validateProvider(opts.provider); err != nil {
		return err
	}

	paths := models.Resolve(opts.modelDir)
	if err := paths.Validate(); err != nil {
		return fmt.Errorf("models are not ready: %w (run `isay setup --model-dir %q`)", err, opts.modelDir)
	}
	engine, err := newSynthesisEngine(paths, opts, stderr)
	if err != nil {
		return err
	}
	defer engine.Close()

	return serveUnix(ctx, socketPath, engine, stdout, stderr)
}

func serveUnix(ctx context.Context, socketPath string, engine generator, stdout, stderr io.Writer) error {
	absSocket, err := filepath.Abs(socketPath)
	if err != nil {
		return fmt.Errorf("resolve socket path: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(absSocket), 0o700); err != nil {
		return fmt.Errorf("create socket directory: %w", err)
	}
	if err := removeStaleSocket(absSocket); err != nil {
		return err
	}

	listener, err := net.Listen("unix", absSocket)
	if err != nil {
		return fmt.Errorf("listen on %s: %w", absSocket, err)
	}
	defer listener.Close()
	defer os.Remove(absSocket)
	if err := os.Chmod(absSocket, 0o600); err != nil {
		return fmt.Errorf("secure socket %s: %w", absSocket, err)
	}

	fmt.Fprintf(stdout, "isay daemon listening on %s\n", absSocket)
	go func() {
		<-ctx.Done()
		listener.Close()
	}()

	var connections sync.WaitGroup
	defer connections.Wait()
	for {
		conn, err := listener.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return fmt.Errorf("accept daemon connection: %w", err)
		}
		connections.Add(1)
		go func() {
			defer connections.Done()
			handleDaemonConnection(ctx, conn, engine, stderr)
		}()
	}
}

func removeStaleSocket(socketPath string) error {
	info, err := os.Lstat(socketPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect socket %s: %w", socketPath, err)
	}
	if info.Mode()&os.ModeSocket == 0 {
		return fmt.Errorf("refusing to replace non-socket path %s", socketPath)
	}

	conn, dialErr := net.DialTimeout("unix", socketPath, 250*time.Millisecond)
	if dialErr == nil {
		conn.Close()
		return fmt.Errorf("another isay daemon is already listening on %s", socketPath)
	}
	if err := os.Remove(socketPath); err != nil {
		return fmt.Errorf("remove stale socket %s: %w", socketPath, err)
	}
	return nil
}

func handleDaemonConnection(ctx context.Context, conn net.Conn, engine generator, stderr io.Writer) {
	defer conn.Close()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	var request daemonRequest
	if err := json.NewDecoder(io.LimitReader(conn, 1024*1024)).Decode(&request); err != nil {
		writeDaemonResponse(conn, daemonResponse{Version: daemonProtocolVersion, Error: "decode request: " + err.Error()})
		return
	}
	_ = conn.SetDeadline(time.Time{})
	if request.Version != daemonProtocolVersion {
		writeDaemonResponse(conn, daemonResponse{
			Version: daemonProtocolVersion,
			Error:   fmt.Sprintf("protocol version mismatch: client=%d server=%d", request.Version, daemonProtocolVersion),
		})
		return
	}
	if err := validateGenerationRequest(request.Generation); err != nil {
		writeDaemonResponse(conn, daemonResponse{Version: daemonProtocolVersion, Error: err.Error()})
		return
	}

	requestCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		_, _ = io.Copy(io.Discard, conn)
		cancel()
	}()
	result, err := engine.Generate(requestCtx, request.Generation, stderr)
	response := daemonResponse{Version: daemonProtocolVersion, Result: result}
	if err != nil {
		response.Error = err.Error()
	}
	writeDaemonResponse(conn, response)
}

func writeDaemonResponse(conn net.Conn, response daemonResponse) {
	_ = json.NewEncoder(conn).Encode(response)
}

func requestDaemon(ctx context.Context, socketPath string, request generationRequest) (generationResult, bool, error) {
	info, err := os.Lstat(socketPath)
	if errors.Is(err, os.ErrNotExist) {
		return generationResult{}, false, nil
	}
	if err != nil {
		return generationResult{}, false, err
	}
	if info.Mode()&os.ModeSocket == 0 {
		return generationResult{}, false, fmt.Errorf("daemon path is not a socket: %s", socketPath)
	}

	conn, err := (&net.Dialer{}).DialContext(ctx, "unix", socketPath)
	if err != nil {
		return generationResult{}, false, err
	}
	defer conn.Close()
	done := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			conn.Close()
		case <-done:
		}
	}()
	defer close(done)

	wireRequest := daemonRequest{Version: daemonProtocolVersion, Generation: request}
	if err := json.NewEncoder(conn).Encode(wireRequest); err != nil {
		return generationResult{}, true, fmt.Errorf("send daemon request: %w", err)
	}
	var response daemonResponse
	if err := json.NewDecoder(conn).Decode(&response); err != nil {
		return generationResult{}, true, fmt.Errorf("read daemon response: %w", err)
	}
	if response.Version != daemonProtocolVersion {
		return generationResult{}, true, fmt.Errorf("daemon protocol version mismatch: client=%d server=%d", daemonProtocolVersion, response.Version)
	}
	if response.Error != "" {
		return generationResult{}, true, errors.New(response.Error)
	}
	return response.Result, true, nil
}

func validateGenerationRequest(req generationRequest) error {
	if strings.TrimSpace(req.Text) == "" {
		return errors.New("text to synthesize is required")
	}
	if strings.TrimSpace(req.Reference) == "" || strings.TrimSpace(req.ReferenceText) == "" {
		return errors.New("reference audio and transcript are required")
	}
	if strings.TrimSpace(req.Output) == "" {
		return errors.New("output path is required")
	}
	if req.Steps < 1 || req.Speed <= 0 || req.MinChars < 1 {
		return errors.New("invalid synthesis parameters")
	}
	return nil
}

func defaultSocketPath() string {
	if value := strings.TrimSpace(os.Getenv("ISAY_SOCKET")); value != "" {
		return value
	}
	if cacheDir, err := os.UserCacheDir(); err == nil {
		return filepath.Join(cacheDir, "isay", "isay.sock")
	}
	return filepath.Join(os.TempDir(), fmt.Sprintf("isay-%d", os.Getuid()), "isay.sock")
}

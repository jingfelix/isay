package app

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/jingfelix/isay/internal/models"
	"github.com/jingfelix/isay/internal/playback"
)

const usage = `isay clones a voice from a reference WAV and synthesizes speech locally.

Usage:
  isay setup [options]
  isay record -o FILE [options]
  isay serve [options]
  isay synthesize [options] <text>
  isay [options] <text>

Setup options:
  --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)
  --force                download models again

Record options:
  -o, --output FILE      output WAV file (required)
  --duration DURATION    stop automatically, for example 10s
  --sample-rate HZ       sample rate (default: 48000)
  --channels N           1 for mono or 2 for stereo (default: 1)
  --force                replace an existing output file

Serve options:
  --socket PATH          Unix socket (default: $ISAY_SOCKET or user cache)
  --model-dir DIR        model directory (default: $ISAY_MODEL_DIR or ./models)
  --provider NAME        auto, coreml, cpu, or cuda (default: auto)
  --threads N            inference threads (default: up to 4)
  --debug                enable sherpa-onnx debug logging

Synthesis options:
  -r, --reference FILE   reference mono WAV file (required)
  --reference-text TEXT  exact transcript of the reference WAV (required)
  -o, --output FILE      save to a WAV file (default: output.wav unless --play)
  -p, --play             play through the default speaker
  --text TEXT            text to synthesize (alternative to positional text)
  --model-dir DIR        model directory used by local fallback
  --provider NAME        local provider: auto, coreml, cpu, or cuda
  --threads N            local inference threads (default: up to 4)
  --steps N              ZipVoice flow-matching steps (default: 4)
  --speed NUMBER         speech speed (default: 1.0)
  --min-chars N          minimum characters per sentence chunk (default: 10)
  --socket PATH          Unix socket used to find an isay daemon
  --no-daemon            always load the model in this process
  --debug                enable local sherpa-onnx debug logging

Examples:
  isay setup
  isay record -o reference.wav
  isay record -o reference.wav --duration 10s
  isay serve
  isay -r reference.wav --reference-text "参考音频的准确转录" \
    -o greeting.wav "你好，这是由 isay 生成的语音。"
`

// Run executes the CLI and returns a process exit code.
func Run(ctx context.Context, args []string, stdout, stderr io.Writer, version string) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}

	switch args[0] {
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	case "version", "--version":
		fmt.Fprintf(stdout, "isay %s\n", version)
		return 0
	case "setup":
		if err := runSetup(ctx, args[1:], stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "isay: %v\n", err)
			return 1
		}
		return 0
	case "record":
		if err := runRecord(ctx, args[1:], os.Stdin, stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "isay: %v\n", err)
			return 1
		}
		return 0
	case "serve":
		if err := runServe(ctx, args[1:], stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "isay: %v\n", err)
			return 1
		}
		return 0
	case "synthesize", "say":
		args = args[1:]
	}

	if err := runSynthesize(ctx, args, stderr); err != nil {
		fmt.Fprintf(stderr, "isay: %v\n", err)
		return 1
	}
	return 0
}

func runSetup(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("setup", flag.ContinueOnError)
	fs.SetOutput(stderr)
	modelDir := defaultModelDir()
	force := false
	fs.StringVar(&modelDir, "model-dir", modelDir, "model directory")
	fs.BoolVar(&force, "force", false, "download models again")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("setup accepts no positional arguments")
	}
	return models.Setup(ctx, modelDir, force, stdout)
}

type synthOptions struct {
	reference     string
	referenceText string
	output        string
	outputSet     bool
	play          bool
	text          string
	modelDir      string
	provider      string
	threads       int
	steps         int
	speed         float64
	minChars      int
	debug         bool
	socket        string
	noDaemon      bool
}

func runSynthesize(ctx context.Context, args []string, stderr io.Writer) error {
	opts, err := parseSynthOptions(args, stderr)
	if err != nil {
		return err
	}
	if err := validateSynthOptions(opts); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	outputPath, temporary, err := prepareOutput(opts)
	if err != nil {
		return err
	}
	if temporary {
		defer os.Remove(outputPath)
	}
	referencePath, err := filepath.Abs(opts.reference)
	if err != nil {
		return fmt.Errorf("resolve reference WAV path: %w", err)
	}
	absOutputPath, err := filepath.Abs(outputPath)
	if err != nil {
		return fmt.Errorf("resolve output WAV path: %w", err)
	}
	request := generationRequest{
		Text:          opts.text,
		Reference:     referencePath,
		ReferenceText: opts.referenceText,
		Output:        absOutputPath,
		Steps:         opts.steps,
		Speed:         opts.speed,
		MinChars:      opts.minChars,
	}

	if !opts.noDaemon {
		socketPath, pathErr := filepath.Abs(opts.socket)
		if pathErr != nil {
			return fmt.Errorf("resolve daemon socket path: %w", pathErr)
		}
		result, connected, daemonErr := requestDaemon(ctx, socketPath, request)
		if connected {
			if daemonErr != nil {
				return fmt.Errorf("daemon synthesis failed: %w", daemonErr)
			}
			fmt.Fprintf(stderr, "Used isay daemon at %s (%s provider)\n", socketPath, result.Provider)
			return finishSynthesis(ctx, opts, outputPath, result, stderr)
		}
		if daemonErr != nil {
			fmt.Fprintf(stderr, "isay daemon unavailable (%v); generating locally\n", daemonErr)
		}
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
	result, err := engine.Generate(ctx, request, stderr)
	if err != nil {
		return err
	}
	return finishSynthesis(ctx, opts, outputPath, result, stderr)
}

func finishSynthesis(ctx context.Context, opts synthOptions, outputPath string, result generationResult, stderr io.Writer) error {
	elapsed := time.Duration(result.ElapsedMillis) * time.Millisecond
	if opts.outputSet || !opts.play {
		fmt.Fprintf(stderr, "Saved %s (%.2fs audio, generated in %s, RTF %.3f)\n", outputPath, result.DurationSeconds, elapsed, result.RTF)
	} else {
		fmt.Fprintf(stderr, "Generated %.2fs audio in %s (RTF %.3f)\n", result.DurationSeconds, elapsed, result.RTF)
	}
	if opts.play {
		fmt.Fprintln(stderr, "Playing through the default speaker…")
		if err := playback.Play(ctx, outputPath); err != nil {
			return err
		}
		fmt.Fprintln(stderr, "Playback finished")
	}
	return nil
}

func parseSynthOptions(args []string, stderr io.Writer) (synthOptions, error) {
	opts := synthOptions{
		modelDir: defaultModelDir(),
		provider: "auto",
		threads:  defaultThreads(),
		steps:    4,
		speed:    1,
		minChars: 10,
		socket:   defaultSocketPath(),
	}
	fs := flag.NewFlagSet("synthesize", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&opts.reference, "reference", "", "reference WAV file")
	fs.StringVar(&opts.reference, "r", "", "reference WAV file")
	fs.StringVar(&opts.referenceText, "reference-text", "", "reference WAV transcript")
	fs.StringVar(&opts.output, "output", opts.output, "output WAV file")
	fs.StringVar(&opts.output, "o", opts.output, "output WAV file")
	fs.BoolVar(&opts.play, "play", false, "play through the default speaker")
	fs.BoolVar(&opts.play, "p", false, "play through the default speaker")
	fs.StringVar(&opts.text, "text", "", "text to synthesize")
	fs.StringVar(&opts.modelDir, "model-dir", opts.modelDir, "model directory")
	fs.StringVar(&opts.provider, "provider", opts.provider, "execution provider")
	fs.IntVar(&opts.threads, "threads", opts.threads, "inference threads")
	fs.IntVar(&opts.steps, "steps", opts.steps, "flow-matching steps")
	fs.Float64Var(&opts.speed, "speed", opts.speed, "speech speed")
	fs.IntVar(&opts.minChars, "min-chars", opts.minChars, "minimum characters per sentence chunk")
	fs.StringVar(&opts.socket, "socket", opts.socket, "daemon Unix socket")
	fs.BoolVar(&opts.noDaemon, "no-daemon", false, "always generate in this process")
	fs.BoolVar(&opts.debug, "debug", false, "enable sherpa-onnx debug logging")
	if err := fs.Parse(args); err != nil {
		return synthOptions{}, err
	}
	if opts.text != "" && fs.NArg() != 0 {
		return synthOptions{}, errors.New("provide text with either --text or positional arguments, not both")
	}
	if opts.text == "" {
		opts.text = strings.Join(fs.Args(), " ")
	}
	fs.Visit(func(item *flag.Flag) {
		if item.Name == "output" || item.Name == "o" {
			opts.outputSet = true
		}
	})
	if !opts.play && !opts.outputSet {
		opts.output = "output.wav"
	}
	return opts, nil
}

func validateSynthOptions(opts synthOptions) error {
	if strings.TrimSpace(opts.reference) == "" {
		return errors.New("--reference is required")
	}
	info, err := os.Stat(opts.reference)
	if err != nil {
		return fmt.Errorf("reference WAV: %w", err)
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return fmt.Errorf("reference WAV is not a non-empty regular file: %s", opts.reference)
	}
	if strings.TrimSpace(opts.referenceText) == "" {
		return errors.New("--reference-text is required and must exactly match the reference WAV")
	}
	if strings.TrimSpace(opts.text) == "" {
		return errors.New("text to synthesize is required")
	}
	if opts.outputSet && strings.TrimSpace(opts.output) == "" {
		return errors.New("--output cannot be empty when provided")
	}
	if !opts.play && strings.TrimSpace(opts.output) == "" {
		return errors.New("use --output to save audio or --play to use the speaker")
	}
	if opts.play && !playback.Supported() {
		return errors.New("--play is currently supported only on macOS")
	}
	if opts.threads < 1 {
		return errors.New("--threads must be at least 1")
	}
	if opts.steps < 1 {
		return errors.New("--steps must be at least 1")
	}
	if opts.speed <= 0 {
		return errors.New("--speed must be greater than 0")
	}
	if opts.minChars < 1 {
		return errors.New("--min-chars must be at least 1")
	}
	if strings.TrimSpace(opts.socket) == "" {
		return errors.New("--socket cannot be empty")
	}
	return validateProvider(opts.provider)
}

func validateProvider(provider string) error {
	switch provider {
	case "auto", "cpu", "coreml", "cuda":
		return nil
	default:
		return fmt.Errorf("unsupported provider %q; use auto, coreml, cpu, or cuda", provider)
	}
}

func prepareOutput(opts synthOptions) (path string, temporary bool, err error) {
	if strings.TrimSpace(opts.output) != "" {
		if err := os.MkdirAll(filepath.Dir(opts.output), 0o755); err != nil {
			return "", false, fmt.Errorf("create output directory: %w", err)
		}
		return opts.output, false, nil
	}

	file, err := os.CreateTemp("", "isay-*.wav")
	if err != nil {
		return "", false, fmt.Errorf("create temporary output: %w", err)
	}
	name := file.Name()
	if err := file.Close(); err != nil {
		os.Remove(name)
		return "", false, fmt.Errorf("close temporary output: %w", err)
	}
	return name, true, nil
}

func defaultModelDir() string {
	if value := strings.TrimSpace(os.Getenv("ISAY_MODEL_DIR")); value != "" {
		return value
	}
	return "models"
}

func defaultThreads() int {
	n := runtime.NumCPU()
	if n > 4 {
		return 4
	}
	if n < 1 {
		return 1
	}
	return n
}

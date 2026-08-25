//go:build darwin

package recorder

/*
#cgo LDFLAGS: -framework Foundation -framework AVFoundation -Wl,-sectcreate,__TEXT,__info_plist,${SRCDIR}/Info.plist
#include <stdlib.h>

typedef void *IsayRecorderHandle;

IsayRecorderHandle isay_recorder_start(const char *path, double sample_rate,
                                       int channels, char *error_message,
                                       int error_message_size);
int isay_recorder_stop(IsayRecorderHandle handle, char *error_message,
                       int error_message_size);
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// Session is an active native audio recording session.
type Session struct {
	mu      sync.Mutex
	handle  C.IsayRecorderHandle
	stopped bool
}

func Supported() bool { return true }

// Start begins recording the default macOS input device as 16-bit PCM WAV.
func Start(path string, sampleRate, channels int) (*Session, error) {
	if path == "" {
		return nil, errors.New("recording path cannot be empty")
	}
	if sampleRate < 8000 {
		return nil, fmt.Errorf("sample rate must be at least 8000 Hz")
	}
	if channels < 1 || channels > 2 {
		return nil, fmt.Errorf("channels must be 1 or 2")
	}

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	errorMessage := make([]C.char, 1024)
	handle := C.isay_recorder_start(
		cPath,
		C.double(sampleRate),
		C.int(channels),
		&errorMessage[0],
		C.int(len(errorMessage)),
	)
	if handle == nil {
		message := C.GoString(&errorMessage[0])
		if message == "" {
			message = "AVFoundation could not start recording"
		}
		return nil, errors.New(message)
	}
	return &Session{handle: handle}, nil
}

// Stop finishes the WAV header and releases the native recorder. It is safe to
// call Stop more than once.
func (s *Session) Stop() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stopped {
		return nil
	}
	s.stopped = true
	errorMessage := make([]C.char, 1024)
	if C.isay_recorder_stop(s.handle, &errorMessage[0], C.int(len(errorMessage))) != 1 {
		message := C.GoString(&errorMessage[0])
		if message == "" {
			message = "AVFoundation could not stop recording"
		}
		return errors.New(message)
	}
	s.handle = nil
	return nil
}

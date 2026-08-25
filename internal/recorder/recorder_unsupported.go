//go:build !darwin

package recorder

import "errors"

type Session struct{}

func Supported() bool { return false }

func Start(_ string, _, _ int) (*Session, error) {
	return nil, errors.New("native recording is currently supported only on macOS")
}

func (s *Session) Stop() error { return nil }

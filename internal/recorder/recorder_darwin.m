//go:build darwin

#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>

#include <stdio.h>

static void isay_set_error(char *destination, int size, NSString *message) {
  if (destination == NULL || size <= 0) {
    return;
  }
  snprintf(destination, (size_t)size, "%s",
           message != nil ? [message UTF8String] : "Unknown AVFoundation error");
}

void *isay_recorder_start(const char *path, double sample_rate, int channels,
                          char *error_message, int error_message_size) {
  @autoreleasepool {
    AVAuthorizationStatus status =
        [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    if (status == AVAuthorizationStatusNotDetermined) {
      dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
      __block BOOL granted = NO;
      [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                              completionHandler:^(BOOL allowed) {
                                granted = allowed;
                                dispatch_semaphore_signal(semaphore);
                              }];
      dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
#if !OS_OBJECT_USE_OBJC
      dispatch_release(semaphore);
#endif
      if (!granted) {
        isay_set_error(error_message, error_message_size,
                       @"Microphone permission was denied");
        return NULL;
      }
    } else if (status == AVAuthorizationStatusDenied ||
               status == AVAuthorizationStatusRestricted) {
      isay_set_error(
          error_message, error_message_size,
          @"Microphone access is denied; enable it in System Settings > "
           "Privacy & Security > Microphone");
      return NULL;
    }

    NSString *output_path = [NSString stringWithUTF8String:path];
    NSURL *output_url = [NSURL fileURLWithPath:output_path];
    NSDictionary *settings = @{
      AVFormatIDKey : @(kAudioFormatLinearPCM),
      AVSampleRateKey : @(sample_rate),
      AVNumberOfChannelsKey : @(channels),
      AVLinearPCMBitDepthKey : @16,
      AVLinearPCMIsBigEndianKey : @NO,
      AVLinearPCMIsFloatKey : @NO,
      AVAudioFileTypeKey : @(kAudioFileWAVEType),
      AVEncoderAudioQualityKey : @(AVAudioQualityHigh),
    };

    NSError *error = nil;
    AVAudioRecorder *recorder =
        [[AVAudioRecorder alloc] initWithURL:output_url
                                   settings:settings
                                      error:&error];
    if (recorder == nil) {
      isay_set_error(error_message, error_message_size,
                     error != nil ? [error localizedDescription]
                                  : @"Could not create AVAudioRecorder");
      return NULL;
    }
    if (![recorder prepareToRecord] || ![recorder record]) {
      isay_set_error(error_message, error_message_size,
                     @"The default audio input could not start recording");
      [recorder release];
      return NULL;
    }
    return recorder;
  }
}

int isay_recorder_stop(void *handle, char *error_message,
                       int error_message_size) {
  @autoreleasepool {
    if (handle == NULL) {
      isay_set_error(error_message, error_message_size,
                     @"Recording session is not active");
      return 0;
    }
    AVAudioRecorder *recorder = (AVAudioRecorder *)handle;
    [recorder stop];
    [recorder release];
    return 1;
  }
}


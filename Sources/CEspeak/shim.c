#include "CEspeak.h"

#include <espeak-ng/speak_lib.h>

int isay_espeak_initialize(const char *data_path) {
    return espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path, espeakINITIALIZE_DONT_EXIT) > 0 ? 0 : -1;
}

int isay_espeak_set_voice(const char *name) {
    return espeak_SetVoiceByName(name) == EE_OK ? 0 : -1;
}

const char *isay_espeak_next_clause(const char **text, int *terminator) {
    /* Phoneme mode 0x02 selects IPA output. */
    return espeak_TextToPhonemesWithTerminator((const void **)text, espeakCHARS_AUTO, 0x02, terminator);
}

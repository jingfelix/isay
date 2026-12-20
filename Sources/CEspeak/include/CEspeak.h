#ifndef ISAY_CESPEAK_H
#define ISAY_CESPEAK_H

/* Load phoneme data from the directory that contains espeak-ng-data files. */
int isay_espeak_initialize(const char *data_path);
int isay_espeak_set_voice(const char *name);

/* Translate one clause to IPA and advance *text, which becomes NULL at the end.
 * terminator receives espeak-ng's CLAUSE_* value. The result is owned by
 * espeak-ng and valid until the next call. */
const char *isay_espeak_next_clause(const char **text, int *terminator);

#endif

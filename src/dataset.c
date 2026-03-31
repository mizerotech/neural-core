/*
 * dataset.c - CSV/PDF parsing and dataset management.
 * Author: Codex
 * Date: 2026-03-25
 */

#include "dataset.h"

/* POSIX popen/pclose forward declarations to avoid implicit warnings */
FILE *popen(const char *command, const char *type);
int pclose(FILE *stream);

/** Normalize a value to [0,1]. @param v value @param minv min @param maxv max @return normalized value */
static float normalize_value(float v, float minv, float maxv) {
    if (v < minv) v = minv;
    if (v > maxv) v = maxv;
    if (maxv <= minv) return 0.0f;
    return (v - minv) / (maxv - minv);
}

/** Trim leading/trailing whitespace in-place. @param s input string @return trimmed string */
static char *trim_whitespace(char *s) {
    char *end;
    while (*s && isspace((unsigned char)*s)) {
        s++;
    }
    if (*s == '\0') return s;
    end = s + strlen(s) - 1;
    while (end > s && isspace((unsigned char)*end)) {
        *end = '\0';
        end--;
    }
    return s;
}

/** Remove surrounding double-quotes from a field. @param s field string */
static void strip_quotes(char *s) {
    size_t len = strlen(s);
    if (len >= 2 && s[0] == '"' && s[len - 1] == '"') {
        s[len - 1] = '\0';
        memmove(s, s + 1, len - 1);
    }
}

/** Replace semicolons with commas if comma is absent. @param line input line */
static void replace_semicolon_if_needed(char *line) {
    if (strchr(line, ';') && !strchr(line, ',')) {
        char *p = line;
        while (*p) {
            if (*p == ';') *p = ',';
            p++;
        }
    }
}

/** Parse CSV line into fields. @param line line buffer @param fields output array @param max_fields cap @return field count */
static int parse_csv_line(char *line, char **fields, int max_fields) {
    int count = 0;
    int in_quotes = 0;
    char *p = line;
    char *start = line;

    while (*p) {
        if (*p == '"') {
            in_quotes = !in_quotes;
        } else if (*p == ',' && !in_quotes) {
            *p = '\0';
            if (count < max_fields) {
                fields[count++] = start;
            }
            start = p + 1;
        }
        p++;
    }
    if (count < max_fields) {
        fields[count++] = start;
    }
    return count;
}

static int str_eq_nocase(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return 0;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

/** Parse float field with validation. @param s field string @param out output @return 0 on success */
static int parse_float_field(const char *s, float *out) {
    char buf[64];
    char *end;
    size_t i, n;

    if (!s) return 1;
    n = strlen(s);
    if (n >= sizeof(buf)) return 1;
    for (i = 0; i < n; i++) {
        buf[i] = (s[i] == ',') ? '.' : s[i];
    }
    buf[n] = '\0';

    *out = strtof(buf, &end);
    if (end == buf) return 1;
    while (*end && isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 1;
    return 0;
}

static float clamp_range(float v, float minv, float maxv) {
    if (v < minv) return minv;
    if (v > maxv) return maxv;
    return v;
}

/** Initialize dataset container. @param ds dataset @return 0 on success */
int dataset_init(Dataset *ds) {
    if (!ds) return 1;
    ds->records = NULL;
    ds->count = 0;
    ds->capacity = 0;
    return 0;
}

/** Free dataset memory. @param ds dataset */
void dataset_free(Dataset *ds) {
    if (!ds) return;
    free(ds->records);
    ds->records = NULL;
    ds->count = 0;
    ds->capacity = 0;
}

static int dataset_push(Dataset *ds, const Student *s) {
    if (ds->count >= ds->capacity) {
        int new_cap = (ds->capacity == 0) ? 128 : ds->capacity * 2;
        Student *tmp = (Student *)realloc(ds->records, (size_t)new_cap * sizeof(Student));
        if (!tmp) {
            fprintf(stderr, "dataset: memory allocation failed.\n");
            return 1;
        }
        ds->records = tmp;
        ds->capacity = new_cap;
    }
    ds->records[ds->count++] = *s;
    return 0;
}

/** Load dataset from CSV. @param filename path @param ds dataset @return 0 on success */
int dataset_load_csv(const char *filename, Dataset *ds) {
    FILE *fp;
    char line[MAX_LINE_LEN];
    int line_num = 0;
    int idx_reg = -1, idx_cat = -1, idx_form = -1, idx_exam = -1, idx_total = -1, idx_att = -1;
    int have_header = 0;

    if (!filename || !ds) {
        fprintf(stderr, "load_csv: invalid arguments.\n");
        return 1;
    }

    fp = fopen(filename, "r");
    if (!fp) {
        fprintf(stderr, "load_csv: unable to open file '%s'.\n", filename);
        return 1;
    }

    ds->count = 0;
    while (fgets(line, sizeof(line), fp)) {
        char raw_line[MAX_LINE_LEN];
        char *fields[MAX_FIELDS];
        int field_count;
        Student s;

        line_num++;
        strncpy(raw_line, line, sizeof(raw_line) - 1);
        raw_line[sizeof(raw_line) - 1] = '\0';

        if (line[0] == '\0' || line[0] == '\n' || line[0] == '\r') {
            continue;
        }

        replace_semicolon_if_needed(line);
        field_count = parse_csv_line(line, fields, MAX_FIELDS);

        if (field_count < 4) {
            fprintf(stderr, "CSV parse error at line %d: %s", line_num, raw_line);
            fclose(fp);
            return 1;
        }

        if (!have_header) {
            int i;
            int header_hits = 0;
            for (i = 0; i < field_count; i++) {
                char *f = trim_whitespace(fields[i]);
                strip_quotes(f);
                if (str_eq_nocase(f, "reg_no")) { idx_reg = i; header_hits++; }
                else if (str_eq_nocase(f, "cat_total")) { idx_cat = i; header_hits++; }
                else if (str_eq_nocase(f, "formative")) { idx_form = i; header_hits++; }
                else if (str_eq_nocase(f, "exam")) { idx_exam = i; header_hits++; }
                else if (str_eq_nocase(f, "total")) { idx_total = i; header_hits++; }
                else if (str_eq_nocase(f, "attendance")) { idx_att = i; header_hits++; }
            }
            if (header_hits >= 3) {
                have_header = 1;
                continue;
            } else {
                idx_reg = 0;
                idx_cat = 1;
                idx_form = 2;
                idx_exam = 3;
                idx_total = (field_count > 4) ? 4 : -1;
                idx_att = (field_count > 5) ? 5 : -1;
            }
        }

        if (idx_reg >= field_count || idx_cat >= field_count || idx_form >= field_count || idx_exam >= field_count) {
            fprintf(stderr, "CSV parse error at line %d: %s", line_num, raw_line);
            fclose(fp);
            return 1;
        }

        memset(&s, 0, sizeof(s));
        {
            char *f_reg = trim_whitespace(fields[idx_reg]);
            char *f_cat = trim_whitespace(fields[idx_cat]);
            char *f_form = trim_whitespace(fields[idx_form]);
            char *f_exam = trim_whitespace(fields[idx_exam]);
            strip_quotes(f_reg);
            strip_quotes(f_cat);
            strip_quotes(f_form);
            strip_quotes(f_exam);

            if (parse_float_field(f_cat, &s.cat_total) != 0 ||
                parse_float_field(f_form, &s.formative) != 0 ||
                parse_float_field(f_exam, &s.exam) != 0) {
                fprintf(stderr, "CSV parse error at line %d: %s", line_num, raw_line);
                fclose(fp);
                return 1;
            }

            strncpy(s.reg_no, f_reg, sizeof(s.reg_no) - 1);
            s.reg_no[sizeof(s.reg_no) - 1] = '\0';

            if (idx_total >= 0 && idx_total < field_count) {
                char *f_total = trim_whitespace(fields[idx_total]);
                strip_quotes(f_total);
                if (parse_float_field(f_total, &s.total) != 0) {
                    s.total = s.cat_total + s.formative + s.exam;
                }
            } else {
                s.total = s.cat_total + s.formative + s.exam;
            }

            s.attendance = 100.0f;
            if (idx_att >= 0 && idx_att < field_count) {
                char *f_att = trim_whitespace(fields[idx_att]);
                strip_quotes(f_att);
                if (parse_float_field(f_att, &s.attendance) != 0) {
                    s.attendance = 100.0f;
                }
            }
            s.attendance = clamp_range(s.attendance, 0.0f, 100.0f);
        }

        if (dataset_push(ds, &s) != 0) {
            fclose(fp);
            return 1;
        }
    }

    fclose(fp);

    if (ds->count == 0) {
        fprintf(stderr, "load_csv: no data rows found.\n");
        return 1;
    }

    return 0;
}

/** Load dataset from PDF by calling pdftotext. @param filename path @param ds dataset @return 0 on success */
int dataset_load_pdf(const char *filename, Dataset *ds) {
    FILE *fp;
    char line[MAX_LINE_LEN];
    char cmd[MAX_PATH_LEN + 64];

    if (!filename || !ds) {
        fprintf(stderr, "load_pdf: invalid arguments.\n");
        return 1;
    }

    snprintf(cmd, sizeof(cmd), "pdftotext -layout '%s' -", filename);
    fp = popen(cmd, "r");
    if (!fp) {
        fprintf(stderr, "load_pdf: unable to run pdftotext.\n");
        return 1;
    }

    ds->count = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *toks[MAX_FIELDS];
        int count = 0;
        char *p = line;
        Student s;

        if (!strstr(line, "25RP")) {
            continue;
        }

        while (*p) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            toks[count++] = p;
            while (*p && !isspace((unsigned char)*p)) p++;
            if (*p) { *p = '\0'; p++; }
            if (count >= MAX_FIELDS) break;
        }

        if (count == 15) {
            /* Insert placeholder at index 4 to align columns */
            if (count + 1 < MAX_FIELDS) {
                int i;
                for (i = count; i > 4; i--) {
                    toks[i] = toks[i - 1];
                }
                toks[4] = (char *)"NA";
                count++;
            }
        }

        if (count < 16) {
            continue;
        }

        memset(&s, 0, sizeof(s));
        strncpy(s.reg_no, toks[1], sizeof(s.reg_no) - 1);
        s.reg_no[sizeof(s.reg_no) - 1] = '\0';
        s.attendance = 100.0f;

        if (parse_float_field(toks[10], &s.cat_total) != 0 ||
            parse_float_field(toks[11], &s.formative) != 0 ||
            parse_float_field(toks[12], &s.exam) != 0 ||
            parse_float_field(toks[14], &s.total) != 0) {
            continue;
        }

        if (dataset_push(ds, &s) != 0) {
            pclose(fp);
            return 1;
        }
    }

    pclose(fp);

    if (ds->count == 0) {
        fprintf(stderr, "load_pdf: no data rows found.\n");
        return 1;
    }

    return 0;
}

/** Save dataset to CSV. @param filename path @param ds dataset @return 0 on success */
int dataset_save_csv(const char *filename, const Dataset *ds) {
    FILE *fp;
    int i;

    if (!filename || !ds) {
        fprintf(stderr, "save_csv: invalid arguments.\n");
        return 1;
    }

    fp = fopen(filename, "w");
    if (!fp) {
        fprintf(stderr, "save_csv: unable to open file '%s'.\n", filename);
        return 1;
    }

    fprintf(fp, "reg_no,cat_total,formative,exam,total,attendance\n");
    for (i = 0; i < ds->count; i++) {
        fprintf(fp, "%s,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                ds->records[i].reg_no,
                ds->records[i].cat_total,
                ds->records[i].formative,
                ds->records[i].exam,
                ds->records[i].total,
                ds->records[i].attendance);
    }

    fclose(fp);
    return 0;
}

/** Normalize dataset features in-place. @param ds dataset */
void dataset_normalize(Dataset *ds) {
    int i;
    float min_cat = 1.0e9f, max_cat = -1.0e9f;
    float min_form = 1.0e9f, max_form = -1.0e9f;
    float min_exam = 1.0e9f, max_exam = -1.0e9f;

    if (!ds || !ds->records) return;

    for (i = 0; i < ds->count; i++) {
        if (ds->records[i].cat_total < min_cat) min_cat = ds->records[i].cat_total;
        if (ds->records[i].cat_total > max_cat) max_cat = ds->records[i].cat_total;
        if (ds->records[i].formative < min_form) min_form = ds->records[i].formative;
        if (ds->records[i].formative > max_form) max_form = ds->records[i].formative;
        if (ds->records[i].exam < min_exam) min_exam = ds->records[i].exam;
        if (ds->records[i].exam > max_exam) max_exam = ds->records[i].exam;
    }

    for (i = 0; i < ds->count; i++) {
        ds->records[i].cat_total = normalize_value(ds->records[i].cat_total, min_cat, max_cat);
        ds->records[i].formative = normalize_value(ds->records[i].formative, min_form, max_form);
        ds->records[i].exam = normalize_value(ds->records[i].exam, min_exam, max_exam);
    }
}

/** Shuffle dataset records in-place. @param ds dataset */
void dataset_shuffle(Dataset *ds) {
    int i;
    if (!ds || !ds->records || ds->count < 2) return;
    for (i = ds->count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Student tmp = ds->records[i];
        ds->records[i] = ds->records[j];
        ds->records[j] = tmp;
    }
}

/** Split dataset into train/test sets. @param ds dataset @param train output @param test output @param test_ratio ratio (0-1) @return 0 on success */
int dataset_split(const Dataset *ds, Dataset *train, Dataset *test, float test_ratio) {
    int n_test, n_train;
    int i;
    Student *tmp;

    if (!ds || !ds->records || ds->count < 2 || !train || !test) {
        return 1;
    }
    if (test_ratio <= 0.0f || test_ratio >= 1.0f) {
        return 1;
    }

    n_test = (int)(ds->count * test_ratio);
    if (n_test < 1) n_test = 1;
    if (n_test >= ds->count) n_test = ds->count - 1;
    n_train = ds->count - n_test;

    tmp = (Student *)malloc((size_t)ds->count * sizeof(Student));
    if (!tmp) return 1;
    memcpy(tmp, ds->records, (size_t)ds->count * sizeof(Student));

    for (i = ds->count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Student swap = tmp[i];
        tmp[i] = tmp[j];
        tmp[j] = swap;
    }

    dataset_init(train);
    dataset_init(test);

    train->records = (Student *)malloc((size_t)n_train * sizeof(Student));
    test->records = (Student *)malloc((size_t)n_test * sizeof(Student));
    if (!train->records || !test->records) {
        free(tmp);
        free(train->records);
        free(test->records);
        return 1;
    }
    train->count = n_train;
    train->capacity = n_train;
    test->count = n_test;
    test->capacity = n_test;

    memcpy(train->records, tmp, (size_t)n_train * sizeof(Student));
    memcpy(test->records, tmp + n_train, (size_t)n_test * sizeof(Student));

    free(tmp);
    return 0;
}

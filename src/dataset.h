#ifndef DATASET_H
#define DATASET_H

/*
 * dataset.h - CSV parsing and dataset management.
 * Author: Codex
 * Date: 2026-03-25
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "config.h"

typedef struct {
    char reg_no[16];
    float cat_total;    /* Continuous assessment total */
    float formative;    /* Formative score */
    float exam;         /* Summative exam score */
    float total;        /* Overall total from source */
    float attendance;   /* Attendance percentage (0-100) */
} Student;

typedef struct {
    Student *records;
    int count;
    int capacity;
} Dataset;

int dataset_init(Dataset *ds);
void dataset_free(Dataset *ds);
int dataset_load_csv(const char *filename, Dataset *ds);
int dataset_load_pdf(const char *filename, Dataset *ds);
int dataset_save_csv(const char *filename, const Dataset *ds);
void dataset_normalize(Dataset *ds);
void dataset_shuffle(Dataset *ds);
int dataset_split(const Dataset *ds, Dataset *train, Dataset *test, float test_ratio);

#endif

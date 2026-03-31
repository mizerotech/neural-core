#ifndef CONFIG_H
#define CONFIG_H

/*
 * NeuralCore configuration constants.
 * Author: Codex
 * Date: 2026-03-25
 */

#define APP_NAME "NEURAL CORE v1.0 // RP EDITION"
#define APP_SUBTITLE "Academic Risk Assessment"

#define DEFAULT_LEARNING_RATE 0.10f
#define DEFAULT_EPOCHS 1000
#define DEFAULT_THRESHOLD 0.50f
#define DEFAULT_TEST_SPLIT 0.20f
#define DEFAULT_KMEANS_K 3
#define DEFAULT_KMEANS_ITERS 50

#define PASS_MARK 50.0f
#define MIN_ATTENDANCE 80.0f

#define STUDYTIME_MIN 1.0f
#define STUDYTIME_MAX 4.0f
#define ABSENCES_MIN 0.0f
#define ABSENCES_MAX 93.0f
#define FAILURES_MIN 0.0f
#define FAILURES_MAX 3.0f

#define MAX_LINE_LEN 2048
#define MAX_FIELDS 64
#define MAX_PATH_LEN 256

typedef struct {
    float learning_rate;
    int epochs;
    float threshold;
    float test_split;
    int kmeans_k;
    int kmeans_iters;
    int demo_mode;
} Settings;

#endif

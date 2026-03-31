/*
 * utils.c - Terminal utilities for NeuralCore.
 * Author: Codex
 * Date: 2026-03-25
 */

#include "utils.h"

/** Clear the terminal screen using ANSI escape codes. */
void clear_screen(void) {
    printf("\x1b[2J\x1b[H");
}

/** Busy-wait sleep in milliseconds. @param ms duration in milliseconds. */
void sleep_ms(int ms) {
    clock_t start = clock();
    clock_t ticks = (clock_t)ms * (CLOCKS_PER_SEC / 1000);
    while ((clock() - start) < ticks) {
        /* busy wait */
    }
}

/** Print text with a typewriter effect. @param text string to print. @param ms_delay delay per char. */
void typewriter(const char *text, int ms_delay) {
    size_t i;
    if (!text) return;
    for (i = 0; text[i] != '\0'; i++) {
        putchar(text[i]);
        fflush(stdout);
        if (ms_delay > 0) {
            sleep_ms(ms_delay);
        }
    }
}

/** Render a progress bar. @param progress 0.0-1.0 @param width bar width. */
void print_progress_bar(float progress, int width) {
    int filled;
    int i;
    if (progress < 0.0f) progress = 0.0f;
    if (progress > 1.0f) progress = 1.0f;
    filled = (int)(progress * width);
    printf("[");
    for (i = 0; i < width; i++) {
        if (i < filled) {
            printf("█");
        } else {
            printf("░");
        }
    }
    printf("] %3d%%", (int)(progress * 100.0f));
}

/** Read a line from stdin, trimming newline. @param buf output buffer. @param size buffer size. @return 0 on success. */
int read_line(char *buf, size_t size) {
    size_t len;
    if (!fgets(buf, (int)size, stdin)) {
        return 1;
    }
    len = strlen(buf);
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
        buf[len - 1] = '\0';
        len--;
    }
    return 0;
}

/** Get terminal width from environment (COLUMNS). @return width or 80 */
int terminal_width(void) {
    const char *cols = getenv("COLUMNS");
    if (cols) {
        char *end;
        long v = strtol(cols, &end, 10);
        if (end != cols && v > 0 && v < 500) {
            return (int)v;
        }
    }
    return 80;
}

/** Format timestamp as YYYYMMDD_HHMMSS. @param buf output @param size buffer size @param t time */
void format_timestamp(char *buf, size_t size, time_t t) {
    struct tm *tm_info = localtime(&t);
    if (!buf || size < 16 || !tm_info) {
        if (buf && size > 0) buf[0] = '\0';
        return;
    }
    snprintf(buf, size, "%04d%02d%02d_%02d%02d%02d",
             tm_info->tm_year + 1900,
             tm_info->tm_mon + 1,
             tm_info->tm_mday,
             tm_info->tm_hour,
             tm_info->tm_min,
             tm_info->tm_sec);
}

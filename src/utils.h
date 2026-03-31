#ifndef UTILS_H
#define UTILS_H

/*
 * Utility helpers for terminal UI.
 * Author: Codex
 * Date: 2026-03-25
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ctype.h>

#define CLR_RESET "\x1b[0m"
#define CLR_BOLD  "\x1b[1m"
#define CLR_CYAN  "\x1b[36m"
#define CLR_GREEN "\x1b[32m"
#define CLR_GREEN_BRIGHT "\x1b[92m"
#define CLR_RED   "\x1b[31m"
#define CLR_YELLOW "\x1b[33m"
#define CLR_MAG   "\x1b[35m"
#define CLR_DIM   "\x1b[2m"

void clear_screen(void);
void sleep_ms(int ms);
void typewriter(const char *text, int ms_delay);
void print_progress_bar(float progress, int width);
int read_line(char *buf, size_t size);
int terminal_width(void);
void format_timestamp(char *buf, size_t size, time_t t);

#endif

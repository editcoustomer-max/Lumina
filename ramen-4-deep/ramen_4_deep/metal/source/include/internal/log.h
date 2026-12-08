#pragma once

#include <stdarg.h>


void ramen_4_deep_format_log(const char* format, va_list args);

__attribute__((__format__(__printf__, 1, 2)))
inline static void ramen_4_deep_log(const char* format, ...) {
    va_list args;
    va_start(args, format);
    ramen_4_deep_format_log(format, args);
    va_end(args);
}

#define RAMEN_4_DEEP_LOG_ERROR(message, ...) \
    ramen_4_deep_log("Error: " message "\n", ##__VA_ARGS__)

#define RAMEN_4_DEEP_LOG_WARNING(message, ...) \
    ramen_4_deep_log("Warning: " message "\n", ##__VA_ARGS__)

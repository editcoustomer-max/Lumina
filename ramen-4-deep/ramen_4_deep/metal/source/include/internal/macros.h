#pragma once

/***** Architecture detection macros *****/

#ifdef RAMEN_4_DEEP_ARCH_X86_64
    #if RAMEN_4_DEEP_ARCH_X86_64 != 0 && RAMEN_4_DEEP_ARCH_X86_64 != 1
        #error "Invalid RAMEN_4_DEEP_ARCH_X86_64 value: must be either 0 or 1"
    #endif
#else
    #if defined(__x86_64__) || defined(_M_X64) && !defined(_M_ARM64EC)
        #define RAMEN_4_DEEP_ARCH_X86_64 1
    #else
        #define RAMEN_4_DEEP_ARCH_X86_64 0
    #endif
#endif

#ifdef RAMEN_4_DEEP_ARCH_ARM64
    #if RAMEN_4_DEEP_ARCH_ARM64 != 0 && RAMEN_4_DEEP_ARCH_ARM64 != 1
        #error "Invalid RAMEN_4_DEEP_ARCH_ARM64 value: must be either 0 or 1"
    #endif
#else
    #if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
        #define RAMEN_4_DEEP_ARCH_ARM64 1
    #else
        #define RAMEN_4_DEEP_ARCH_ARM64 0
    #endif
#endif

#if RAMEN_4_DEEP_ARCH_X86_64 + RAMEN_4_DEEP_ARCH_ARM64 == 0
    #error "Unsupported architecture: neither x86-64 nor ARM64 detected"
#elif RAMEN_4_DEEP_ARCH_X86_64 + RAMEN_4_DEEP_ARCH_ARM64 != 1
    #error "Inconsistent architecture detection: both x86-64 and ARM64 detection macros are specified"
#endif

/***** Compiler portability macros *****/

#ifndef RAMEN_4_DEEP_LIKELY
    #if defined(__GNUC__)
        #define RAMEN_4_DEEP_LIKELY(condition) (__builtin_expect(!!(condition), 1))
    #else
        #define RAMEN_4_DEEP_LIKELY(condition) (!!(condition))
    #endif
#endif

#ifndef RAMEN_4_DEEP_UNLIKELY
    #if defined(__GNUC__)
        #define RAMEN_4_DEEP_UNLIKELY(condition) (__builtin_expect(!!(condition), 0))
    #else
        #define RAMEN_4_DEEP_UNLIKELY(condition) (!!(condition))
    #endif
#endif

#ifndef RAMEN_4_DEEP_UNPREDICTABLE
    #if defined(__has_builtin)
        #if __has_builtin(__builtin_unpredictable)
            #define RAMEN_4_DEEP_UNPREDICTABLE(condition) (__builtin_unpredictable(!!(condition)))
        #endif
    #endif
#endif
#ifndef RAMEN_4_DEEP_UNPREDICTABLE
    #if defined(__GNUC__) && (__GNUC__ >= 9) && !defined(__INTEL_COMPILER)
        #define RAMEN_4_DEEP_UNPREDICTABLE(condition) (__builtin_expect_with_probability(!!(condition), 0, 0.5))
    #else
        #define RAMEN_4_DEEP_UNPREDICTABLE(condition) (!!(condition))
    #endif
#endif

// Disable padding for structure members.
#ifndef RAMEN_4_DEEP_DENSELY_PACKED_STRUCTURE
    #if defined(__GNUC__)
        #define RAMEN_4_DEEP_DENSELY_PACKED_STRUCTURE __attribute__((__packed__))
    #else
        #error "Compiler-specific implementation of RAMEN_4_DEEP_DENSELY_PACKED_STRUCTURE required"
    #endif
#endif

#ifndef RAMEN_4_DEEP_ALIGN
    #if defined(__GNUC__)
        #define RAMEN_4_DEEP_ALIGN(alignment) __attribute__((__aligned__(alignment)))
    #elif defined(_MSC_VER)
        #define RAMEN_4_DEEP_ALIGN(alignment) __declspec(align(alignment))
    #else
        #error "Compiler-specific implementation of RAMEN_4_DEEP_ALIGN required"
    #endif
#endif

#ifndef RAMEN_4_DEEP_FORCE_INLINE
    #if defined(__GNUC__)
        #define RAMEN_4_DEEP_FORCE_INLINE inline __attribute__((__always_inline__))
    #elif defined(_MSC_VER)
        #define RAMEN_4_DEEP_FORCE_INLINE __forceinline
    #else
        #define RAMEN_4_DEEP_FORCE_INLINE inline
    #endif
#endif

/***** Symbol visibility macros *****/

#ifndef RAMEN_4_DEEP_INTERNAL_SYMBOL
    #if defined(__ELF__)
        #define RAMEN_4_DEEP_INTERNAL_SYMBOL __attribute__((__visibility__("internal")))
    #elif defined(__MACH__)
        #define RAMEN_4_DEEP_INTERNAL_SYMBOL __attribute__((__visibility__("hidden")))
    #else
        #define RAMEN_4_DEEP_INTERNAL_SYMBOL
    #endif
#endif

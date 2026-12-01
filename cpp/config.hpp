#pragma once

// Compiler. clang also defines __GNUC__, so it is checked first.
#if defined(__clang__)
#define ORTHEL_CLANG 1
#elif defined(__GNUC__)
#define ORTHEL_GCC 1
#elif defined(_MSC_VER)
#define ORTHEL_MSVC 1
#endif

// Operating system.
#if defined(_WIN32)
#define ORTHEL_WINDOWS 1
#else
#define ORTHEL_POSIX 1  // assumed: <unistd.h> must exist
#if defined(__APPLE__)
#define ORTHEL_APPLE 1
#endif
#endif

// Architecture and SIMD instruction sets.
#if defined(__aarch64__) || defined(_M_ARM64)
#define ORTHEL_ARM64 1
#if defined(__ARM_NEON) || defined(_M_ARM64)
#define ORTHEL_NEON 1
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#define ORTHEL_X86_64 1
#if defined(__AVX2__)
#define ORTHEL_AVX2 1
#endif
#if defined(__AVX512F__)
#define ORTHEL_AVX512 1
#endif
#endif

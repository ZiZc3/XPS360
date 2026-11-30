// Mbed TLS modules xenia builds. Each one needs its library/*.c file listed in
// the mbedtls target in third_party/CMakeLists.txt.
#ifndef XENIA_MBEDTLS_CONFIG_H_
#define XENIA_MBEDTLS_CONFIG_H_

#define MBEDTLS_AES_C
#define MBEDTLS_BIGNUM_C
#define MBEDTLS_CIPHER_MODE_CBC
#define MBEDTLS_DES_C
#define MBEDTLS_DHM_C
#define MBEDTLS_MD5_C
#define MBEDTLS_MD_C
#define MBEDTLS_SHA1_C
#define MBEDTLS_SHA256_C
#define MBEDTLS_SHA512_C

// XPS360 sysupd: the PS5 build compiles all of mbedTLS (third_party/
// CMakeLists.txt) for the launcher's HTTPS client (app_ps5/xui360/net_http.cc):
// the library's default config, as Hydroid's console HTTPS (mbedtls_hydroid.h):
// no mbedTLS sockets / timing, TLS 1.2, entropy from the kernel (net_http.cc
// mbedtls_hardware_poll: sysctl kern.arandom), no gmtime_r (no console import).
#if defined(__PROSPERO__)
#include "mbedtls/mbedtls_config.h"
#undef MBEDTLS_NET_C
#undef MBEDTLS_TIMING_C
#undef MBEDTLS_SSL_PROTO_TLS1_3
#undef MBEDTLS_HAVE_TIME_DATE
// xboxkrnl's LoadAes wants the round keys at the start of the context.
#undef MBEDTLS_AESNI_C
#undef MBEDTLS_AESCE_C
#undef MBEDTLS_PADLOCK_C
#define MBEDTLS_NO_PLATFORM_ENTROPY
#define MBEDTLS_ENTROPY_HARDWARE_ALT
#endif

#endif  // XENIA_MBEDTLS_CONFIG_H_

/* The same multiply-accumulate core as bench.c, without the ARM start-up code, to be compiled to Xtensa LX7 (ESP32-S3) assembly. */
#define L 256
float dot_fp32(const float *x, const float *w) { float a = 0; for (int i = 0; i < L; i++) a += x[i] * w[i]; return a; }
int dot_16x8(const short *x, const signed char *w) { int a = 0; for (int i = 0; i < L; i++) a += (int)x[i] * (int)w[i]; return a; }
int dot_int8(const signed char *x, const signed char *w) { int a = 0; for (int i = 0; i < L; i++) a += (int)x[i] * (int)w[i]; return a; }

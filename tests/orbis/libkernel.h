#pragma once
#include <stdint.h>
uint64_t sceKernelReadTsc(void);
uint64_t sceKernelGetTscFrequency(void);
int sceKernelUsleep(unsigned us);

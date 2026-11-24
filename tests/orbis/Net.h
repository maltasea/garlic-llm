#pragma once
#include <stdint.h>
#include <stddef.h>
#define ORBIS_NET_AF_INET 2
#define ORBIS_NET_SOCK_STREAM 1
typedef struct OrbisNetSockaddr { uint8_t len, family; char data[14]; } OrbisNetSockaddr;
int sceNetInit(void);
int sceNetSocket(const char* name, int af, int type, int proto);
int sceNetSetsockopt(int fd, int level, int name, const void* v, uint32_t n);
uint16_t sceNetHtons(uint16_t v);
int sceNetBind(int fd, const OrbisNetSockaddr* a, uint32_t n);
int sceNetListen(int fd, int backlog);
int sceNetAccept(int fd, OrbisNetSockaddr* a, uint32_t* n);
int sceNetRecv(int fd, void* p, size_t n, int flags);
int sceNetSend(int fd, const void* p, size_t n, int flags);
int sceNetSocketClose(int fd);

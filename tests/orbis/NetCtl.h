#pragma once
#define ORBIS_NET_CTL_INFO_IP_ADDRESS 14
typedef union OrbisNetCtlInfo { char ip_address[16]; char pad[256]; } OrbisNetCtlInfo;
int sceNetCtlInit(void);
int sceNetCtlGetInfo(int code, OrbisNetCtlInfo* info);

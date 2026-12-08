/* ============================================================================
 * util.c —— 通用工具层
 * ----------------------------------------------------------------------------
 * 职责：内存分配、随机数、计时、文件读取。
 * 本文件不含任何"AI 逻辑"，只是给上层模块提供可靠、可复用的小工具，
 * 这样 data.c / model.c / train.c 里就不会到处出现重复的 malloc 检查代码。
 * ============================================================================ */
#include "ai.h"                    /* 引入全平台公共声明（常量、结构体、函数原型） */
#ifdef _WIN32
#include <direct.h>                /* _mkdir：Windows 上创建目录（POSIX 系统用 sys/stat.h 里的 mkdir）*/
#endif

/* ----------------------------------------------------------------------------
 * 一、内存管理：把"分配失败怎么办"统一在一处处理
 * ---------------------------------------------------------------------------- */

/* 分配 size 字节；失败时打印原因并退出进程，避免每个调用点都写一遍 if(!p)。*/
void *ai_malloc(size_t size)
{
    void *p = malloc(size ? size : 1);              /* size 为 0 时也申请 1 字节，保证返回值非空 */
    if (p == NULL) {                                /* malloc 返回 NULL 表示内存不足 */
        fprintf(stderr, "[fatal] malloc 失败，请求 %zu 字节\n", size); /* 打印请求量便于排查 */
        exit(1);                                    /* 无法继续申请内存，直接结束进程 */
    }
    return p;                                       /* 返回可用指针 */
}

/* 分配并清零：神经网络里大量数组需要"初始为 0"（梯度、Adam 状态都要），
 * calloc 在分配时直接清零，比 malloc 后再 memset 更省事。*/
void *ai_calloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size ? size : 1);   /* 元素个数或元素大小入参为 0 时兜底为 1 */
    if (p == NULL) {                                /* 分配失败 */
        fprintf(stderr, "[fatal] calloc 失败，请求 %zu × %zu 字节\n", n, size); /* 提示规模 */
        exit(1);                                    /* 退出进程 */
    }
    return p;                                       /* 返回已清零的内存块 */
}

/* 调整已分配内存大小：数据集缓冲、文件列表都需要"按需翻倍扩容"。*/
void *ai_realloc(void *p, size_t size)
{
    void *q = realloc(p, size ? size : 1);          /* 交给 libc 完成扩/缩/搬迁 */
    if (q == NULL) {                                /* 扩容失败 */
        fprintf(stderr, "[fatal] realloc 失败，请求 %zu 字节\n", size); /* 打印请求量 */
        exit(1);                                    /* 退出进程 */
    }
    return q;                                       /* 返回新地址（可能与 p 不同） */
}

/* 复制一个 C 字符串：数据集要记住每个收录文件的名字，必须复制而非保存临时指针。*/
char *ai_strdup(const char *s)
{
    size_t n = strlen(s) + 1;                       /* 长度 = 字符数 + 结尾 '\0' */
    char *p = (char *)ai_malloc(n);                 /* 申请同样大小的一块内存 */
    memcpy(p, s, n);                                /* 把内容连同结尾 '\0' 一起拷过去 */
    return p;                                       /* 返回新字符串，由调用方负责 free */
}

/* ----------------------------------------------------------------------------
 * 二、随机数：xorshift64* 伪随机数生成器
 * ----------------------------------------------------------------------------
 * 机器学习的参数初始化、批采样、文本采样都要随机数；固定种子就能复现实验。
 * xorshift64* 只有几次移位与异或，速度极快，统计质量对本演示完全够用。
 * ---------------------------------------------------------------------------- */

static uint64_t g_rng = 0x2545F4914F6CDD1DULL;      /* 全局随机状态；非零即可（全零会让 xorshift 卡死） */

void ai_srand(uint64_t seed)
{
    g_rng = seed ? seed : 0x9E3779B97F4A7C15ULL;    /* 设置种子；用户给 0 时用黄金比率常量兜底 */
}

uint64_t ai_rand_u64(void)
{
    uint64_t x = g_rng;                             /* 取出当前状态 */
    x ^= x >> 12;                                   /* 右移 12 位后异或，扰乱低位 */
    x ^= x << 25;                                   /* 左移 25 位后异或，扰乱高位 */
    x ^= x >> 27;                                   /* 再右移 27 位异或，充分混合 */
    g_rng = x;                                      /* 新状态写回，供下次调用 */
    return x * 0x2545F4914F6CDD1DULL;               /* 乘一个奇数常量做输出混淆（"*"版本的加扰步骤） */
}

uint32_t ai_rand_below(uint32_t n)
{
    return (uint32_t)(ai_rand_u64() % (n ? n : 1)); /* 取模得到 [0, n) 的整数；n 为 0 时兜底为 1 */
}

float ai_rand01(void)
{
    /* 取高 53 位可以得到 [0,1) 上均匀分布的浮点：除以 2^53 归一化。*/
    return (float)((ai_rand_u64() >> 11) * (1.0 / 9007199254740992.0)); /* 9007199254740992.0 == 2^53 */
}

/* ----------------------------------------------------------------------------
 * 三、计时：用 clock() 统计训练耗时（注意它不是 CPU 时间，见下方注释）
 * ---------------------------------------------------------------------------- */

double ai_now(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC; /* 标准说这是进程 CPU 时间，但 MSYS2/MinGW 实测＝挂钟时间 */
}

/* ----------------------------------------------------------------------------
 * 四、文件操作：查询大小、一次性读入内存
 * ---------------------------------------------------------------------------- */

long ai_file_size(const char *path)
{
    struct stat st;                                 /* stat 的结果结构体，含文件大小等元信息 */
    if (stat(path, &st) != 0) return -1;            /* 路径不存在或无权限访问，返回 -1 */
    return (long)st.st_size;                        /* 返回字节数 */
}

uint8_t *ai_read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");                    /* 二进制方式打开：避免 Windows 把 \r\n 自动转成 \n */
    if (f == NULL) return NULL;                     /* 打开失败（权限/被占用等），交给调用方决定是否跳过 */
    fseek(f, 0, SEEK_END);                          /* 定位到文件末尾，以便测量总长度 */
    long size = ftell(f);                           /* 当前位置的偏移量即文件字节数 */
    fseek(f, 0, SEEK_SET);                          /* 定位回开头，准备正式读取 */
    if (size < 0) { fclose(f); return NULL; }       /* ftell 失败（如管道/设备文件），放弃该文件 */
    uint8_t *buf = (uint8_t *)ai_malloc((size_t)size + 1); /* 多分配 1 字节，便于末尾补 '\0' */
    size_t got = fread(buf, 1, (size_t)size, f);    /* 实际读到的字节数，可能少于 size（例如文件被截断） */
    fclose(f);                                      /* 关闭文件句柄，释放系统资源 */
    buf[got] = '\0';                                /* 末尾补零，方便按 C 字符串方式调试查看 */
    *out_len = got;                                 /* 通过出参把真实长度回传调用方 */
    return buf;                                     /* 返回缓冲区首地址，由调用方负责 free */
}

/* 创建"某个文件路径所在的所有目录层级"（例如 tmp/a/b.txt 会依次建出 tmp、tmp/a）。
 * 为什么需要它：默认模型写到 example/models/model.txt，而首次运行（或用户删过）时
 * example/models/ 还不存在，fopen 会直接失败；先建出目录，用户就不用手动 mkdir。
 * 注意 mkdir 一次只能建一层，所以这里要按分隔符从左到右一级一级地建。
 * 目录已存在时 mkdir 会失败，这属于正常情况，刻意忽略它的返回值。*/
void ai_mkdir_parent(const char *path)
{
    char buf[1024];                                 /* 路径的本地副本（在其中临时截断出各级目录名）*/
    size_t n = strlen(path);                        /* 路径总长度 */
    if (n == 0 || n >= sizeof(buf)) return;         /* 空路径或过长：不处理，让 fopen 去报错 */
    memcpy(buf, path, n + 1);                       /* 连结尾 '\0' 一起复制 */

    for (size_t i = 1; i < n; ++i) {                /* 从第 2 个字符扫到文件名之前（第 1 个字符无须判断）*/
        if (buf[i] != '/' && buf[i] != '\\') continue; /* 只对路径分隔符感兴趣，两种写法都接受 */
        char sep = buf[i];                          /* 先记下分隔符，稍后要还原 */
        buf[i] = '\0';                              /* 临时截断：buf 变成"到此为止"的那一级目录 */
#ifdef _WIN32
        _mkdir(buf);                                /* Windows：_mkdir 只取路径参数 */
#else
        mkdir(buf, 0755);                           /* POSIX：附加权限位 0755 = rwxr-xr-x */
#endif
        buf[i] = sep;                               /* 还原分隔符，继续往后找下一级 */
    }
    /* 循环已覆盖所有层级：每个分隔符处都会建出它前面的完整路径，
     * 最后一个分隔符对应的正是文件所在目录，所以无须再补一次。*/
}

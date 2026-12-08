/* ============================================================================
 * data.c —— 数据层：把"本机散落的文本文件"变成一条连续的训练语料
 * ----------------------------------------------------------------------------
 * 大模型训练第一步永远是"数据准备"。本文件做三件事：
 *   1) 递归扫描指定目录，只挑文本类文件（按后缀白名单，避免把 exe/图片读进来）；
 *   2) 把每个文件的内容按字节顺序追加到一块可增长的缓冲区；
 *   3) 统一换行符（CRLF -> LF）、丢掉 '\r' 与 '\0'，让字节流干净一致。
 * 结果：Dataset.buf 是一条连续的 UTF-8 字节流，语言模型只看它，不关心来源文件。
 * ============================================================================ */
#include "ai.h"                    /* 公共声明 */
#include "ai_internal.h"           /* 只有内部模块才需要的补充定义（S_ISDIR 兜底等） */

/* ----------------------------------------------------------------------------
 * 一、文本文件判定：后缀白名单
 * ---------------------------------------------------------------------------- */

/* 允许当语料的扩展名；全部小写，比较前先把文件名转小写。*/
static const char *k_text_ext[] = {
    ".txt", ".md", ".markdown", ".c", ".h", ".cpp", ".hpp", ".cc", ".hh",
    ".py", ".js", ".ts", ".cs", ".java", ".go", ".rs", ".rb", ".php",
    ".json", ".csv", ".tsv", ".log", ".ini", ".cfg", ".conf", ".toml",
    ".yml", ".yaml", ".xml", ".html", ".htm", ".css", ".sql", ".sh",
    ".ps1", ".psm1", ".bat", ".cmd", ".tex", ".rst", ".srt", ".vtt",
    NULL                            /* 结束哨兵：遍历到 NULL 说明比完了 */
};

/* 把大写字母转小写；其它字符原样返回（只用于后缀比较）。*/
static char lower_ascii(char c)
{
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a'); /* 大写转小写 */
    return c;                       /* 其它字符不变 */
}

/* 判断文件名是否以白名单里的某个后缀结尾（不区分大小写）。*/
static int has_text_ext(const char *name)
{
    size_t n = strlen(name);        /* 文件名长度，用于定位后缀起点 */
    for (int i = 0; k_text_ext[i] != NULL; ++i) {          /* 遍历白名单 */
        size_t m = strlen(k_text_ext[i]);                  /* 当前后缀长度 */
        if (n <= m) continue;                              /* 文件名比后缀还短，不可能匹配 */
        const char *tail = name + (n - m);                 /* 指向文件名末尾 m 个字符 */
        int same = 1;                                      /* 假设相同 */
        for (size_t k = 0; k < m; ++k) {                   /* 逐字符比较 */
            if (lower_ascii(tail[k]) != lower_ascii(k_text_ext[i][k])) { same = 0; break; } /* 有一处不同即不等 */
        }
        if (same) return 1;                                /* 命中白名单 */
    }
    return 0;                       /* 没命中任何后缀 */
}

/* ----------------------------------------------------------------------------
 * 二、动态缓冲：翻倍扩容，保证追加操作均摊 O(1)
 * ---------------------------------------------------------------------------- */

/* 确保语料缓冲至少能装 need 字节（当前长度 + 本次追加量）。*/
static void ensure_cap(Dataset *ds, size_t need)
{
    if (ds->len + need <= ds->cap) return;            /* 容量够用，直接返回 */
    size_t newcap = ds->cap ? ds->cap : 4096;         /* 起始容量 4KB */
    while (newcap < ds->len + need) newcap *= 2;      /* 不够就翻倍，直到装得下 */
    ds->buf = (uint8_t *)ai_realloc(ds->buf, newcap); /* 重新申请并搬迁 */
    ds->cap = newcap;                                 /* 记录新容量 */
}

/* 把 n 个字节追加到语料尾部，同时做"字节清洗"：
 *   '\r' 直接丢弃（于是 CRLF 变成 LF，孤立的 CR 也消失）；
 *   '\0' 丢弃（文本文件里出现 NUL 通常意味着混入了二进制内容）。*/
static void append_bytes(Dataset *ds, const uint8_t *src, size_t n)
{
    ensure_cap(ds, n);                                /* 先保证容量足够 */
    for (size_t i = 0; i < n; ++i) {                  /* 逐字节检查 */
        uint8_t b = src[i];                           /* 取出当前字节 */
        if (b == '\r' || b == '\0') continue;         /* 清洗掉回车与零字节 */
        ds->buf[ds->len++] = b;                       /* 写入缓冲并把长度加一 */
    }
}

/* 记录一个成功收录的文件路径（翻倍扩容的字符串数组）。*/
static void push_path(Dataset *ds, const char *path)
{
    if (ds->npaths == ds->cap_paths) {                /* 数组已满，需要扩容 */
        ds->cap_paths = ds->cap_paths ? ds->cap_paths * 2 : 16;   /* 起始 16，之后翻倍 */
        ds->paths = (char **)ai_realloc(ds->paths, sizeof(char *) * (size_t)ds->cap_paths); /* 扩容 */
    }
    ds->paths[ds->npaths++] = ai_strdup(path);        /* 复制路径字符串并计入 */
}

/* ----------------------------------------------------------------------------
 * 三、读取单个文件：字数与容量上限检查 + 追加
 * ---------------------------------------------------------------------------- */

static void read_one_file(Dataset *ds, const char *path, long size)
{
    if (size <= 0) { ds->files_skipped++; return; }                   /* 空文件或查询失败，跳过 */
    if (size > (long)ds->max_file) {                                  /* 超过单文件上限 */
        printf("[data] 跳过（过大 %ld 字节）: %s\n", size, path);       /* 打印原因 */
        ds->files_skipped++;                                          /* 计入跳过数 */
        return;                                                       /* 不读 */
    }
    if (ds->len + (size_t)size > ds->limit) {                         /* 加上该文件会突破总量上限 */
        printf("[data] 跳过（已达总量上限）: %s\n", path);              /* 打印原因 */
        ds->files_skipped++;                                          /* 计入跳过数 */
        return;                                                       /* 不读 */
    }
    size_t got = 0;                                                   /* 实际读到多少字节 */
    uint8_t *raw = ai_read_file(path, &got);                          /* 一次性读入内存 */
    if (raw == NULL) { ds->files_skipped++; return; }                 /* 读失败，跳过 */
    append_bytes(ds, raw, got);                                       /* 清洗后追加到语料缓冲 */
    free(raw);                                                        /* 原始缓冲用完了，释放 */
    push_path(ds, path);                                              /* 记录该文件已收录 */
    ds->files_ok++;                                                   /* 成功计数加一 */
}

/* ----------------------------------------------------------------------------
 * 四、目录递归：遍历一层目录，对每个条目决定"读文件 / 递归子目录 / 跳过"
 * ---------------------------------------------------------------------------- */

static void scan_dir(Dataset *ds, const char *dir, int depth, int *stop)
{
    if (depth > MAX_DIR_DEPTH) return;                /* 超过递归深度上限，防止畸形目录树 */
    DIR *d = opendir(dir);                            /* 打开目录（结束时要 closedir） */
    if (d == NULL) { ds->files_skipped++; return; }   /* 打不开（不存在/无权限），跳过 */
    struct dirent *e = NULL;                          /* 目录项指针，由 readdir 填充 */
    while ((e = readdir(d)) != NULL) {                /* 逐个读取目录项直到返回 NULL 表示读完 */
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue; /* 跳过 . 与 .. */
        if (e->d_name[0] == '.') continue;            /* 跳过隐藏文件/隐藏目录（如 .git） */
        if (ds->len >= ds->limit) { *stop = 1; break; } /* 已达总量上限，立刻停止扫描 */
        char full[1024];                              /* 拼出的完整路径缓冲 */
        snprintf(full, sizeof(full), "%s/%s", dir, e->d_name); /* 用 '/' 拼接（Windows 也接受） */
        struct stat st;                               /* 该条目的元信息 */
        if (stat(full, &st) != 0) { ds->files_skipped++; continue; } /* 查询失败，跳过 */
        if (S_ISDIR(st.st_mode)) {                    /* 是目录：递归下去 */
            scan_dir(ds, full, depth + 1, stop);      /* 深度加一，继续遍历 */
        } else if (S_ISREG(st.st_mode) && has_text_ext(e->d_name)) { /* 是普通文件且后缀属于白名单 */
            read_one_file(ds, full, (long)st.st_size); /* 读入并追加 */
        } else {                                      /* 其它情况（二进制/无后缀） */
            ds->files_skipped++;                      /* 计入跳过 */
        }
    }
    closedir(d);                                      /* 关闭目录句柄 */
}

/* ----------------------------------------------------------------------------
 * 五、对外接口
 * ---------------------------------------------------------------------------- */

/* 初始化数据集：全部清零，只设置总量上限。*/
void dataset_init(Dataset *ds, size_t limit)
{
    memset(ds, 0, sizeof(*ds));                       /* 所有字段置零，避免野指针 */
    ds->limit = limit ? limit : DEF_TOTAL_BYTES;      /* 未指定上限时用默认值 */
    ds->max_file = MAX_FILE_BYTES;                    /* 单文件上限先用默认值，调用者可改 */
}

/* 从 root 目录开始递归收集语料；成功返回 0。*/
int dataset_scan(Dataset *ds, const char *root)
{
    long rsize = ai_file_size(root);                  /* 先看 root 本身是否可访问 */
    if (rsize < 0) {                                  /* 路径不存在或无法访问 */
        fprintf(stderr, "[data] 语料路径不存在: %s\n", root); /* 明确提示 */
        return -1;                                    /* 让上层可以判断并退出 */
    }
    int stop = 0;                                     /* "达到上限"信号，交给递归提前退出 */
    struct stat st;                                   /* root 自身的元信息 */
    if (stat(root, &st) == 0 && S_ISREG(st.st_mode)) { /* root 直接指向一个文件（而不是目录） */
        read_one_file(ds, root, (long)st.st_size);    /* 那就当成单个语料文件读入 */
        return 0;                                     /* 单个文件无需递归扫描 */
    }
    scan_dir(ds, root, 0, &stop);                     /* 从第 0 层开始扫描 */
    return 0;                                         /* 扫描完成 */
}

/* 打印数据准备情况：多少文件、多少字节、跳过多少、前几个文件名。*/
void dataset_report(const Dataset *ds)
{
    printf("[data] 收录文件 %d 个，跳过 %d 个，语料总量 %zu 字节（上限 %zu）\n",
           ds->files_ok, ds->files_skipped, ds->len, ds->limit); /* 关键统计 */
    int show = ds->npaths < 6 ? ds->npaths : 6;               /* 最多展示 6 个文件名 */
    for (int i = 0; i < show; ++i) printf("       - %s\n", ds->paths[i]); /* 逐个打印 */
    if (ds->npaths > show) printf("       - ... 共 %d 个文件\n", ds->npaths); /* 其余省略 */
}

/* 释放数据集所有内存（paths 数组元素、数组本身、语料缓冲）。*/
void dataset_free(Dataset *ds)
{
    for (int i = 0; i < ds->npaths; ++i) free(ds->paths[i]);  /* 逐个释放路径字符串 */
    free(ds->paths);                                          /* 释放指针数组 */
    free(ds->buf);                                            /* 释放语料缓冲 */
    memset(ds, 0, sizeof(*ds));                               /* 清空结构体，防止误用 */
}

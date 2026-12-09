/* ============================================================================
 * ai.h —— 「纯 C 从零搭建的 AI 训练平台」公共头文件
 * ----------------------------------------------------------------------------
 * 本文件集中定义三样东西，让其它 .c 文件都能"看见"整个平台的能力：
 *   1) 全局常量：超参数默认值、模型文件的文本格式标识、各种安全上限；
 *   2) 三个核心数据结构：数据集(Dataset)、分词器(Tokenizer)、模型(Model)；
 *   3) 各模块对外暴露的函数原型（util / data / token / model / train）。
 * 编译单元之间靠这份声明通信，实现细节分别放在各自的 .c 文件里。
 * ============================================================================ */
#ifndef AI_H                       /* 头文件保护宏：第一次包含本文件时该宏未定义 */
#define AI_H                       /* 立刻定义它，于是第二次包含时整段内容被跳过 */

#include <stdio.h>                 /* printf/fprintf/fopen/fread/fwrite：控制台与文件 IO */
#include <stdlib.h>                /* malloc/calloc/realloc/free/exit/atoi/atof：内存与进程控制 */
#include <string.h>                /* strlen/strcmp/strncmp/memcpy/memset/strncpy：字符串与内存操作 */
#include <stdint.h>                /* uint8_t/uint32_t/uint64_t/int32_t：明确位宽，保证跨平台一致 */
#include <math.h>                  /* expf/logf/tanhf/sqrtf/powf：神经网络前向与反向所需的数学函数 */
#include <time.h>                  /* clock()/CLOCKS_PER_SEC：统计训练耗时（注：本工具链下 clock() 实测＝挂钟时间） */
#include <dirent.h>                /* opendir/readdir/closedir：递归扫描目录里的语料文件 */
#include <sys/stat.h>              /* stat()：判断某个路径是普通文件还是子目录 */

/* ---------------------------- 全局常量 ---------------------------- */

/* 模型文件是「纯文本」的：可以用记事本 / VS Code 直接打开，一个权重一个数字地看。
 * 名字里的 CAIM3 表示"第 3 版模型格式"，text 表示它是文本（第 1、2 版的魔数是二进制的 CAIM1/CAIM2）。*/
#define AI_FMT_ID     "CAIM3-text" /* 格式标识：写在模型文件开头，加载时先认这一行，防止误加载无关文件 */
#define AI_FMT_VER    1            /* 格式版本号：以后调整文件布局时 +1，便于区分新旧文件 */

/* 两种可选架构的名字：命令行用 --arch 选，模型文件里也按这个名字记录。
 *   mlp         多层感知机（第 1~4 轮的老架构）：把 C 个字符的嵌入首尾拼成 C*D 向量，
 *               过一层 tanh 隐层，再接输出层。实现简单、速度最快，适合先跑通全流程。
 *   transformer 单块 Transformer（本轮的"注意力机制"）：字符嵌入 + 位置嵌入 ->
 *               多头因果自注意力 -> 残差 -> LayerNorm -> 前馈网络 -> 残差 -> LayerNorm。
 *               它不拼接上下文，而是让每个位置显式地"看向"前面若干个位置。*/
#define AI_ARCH_MLP   0            /* 架构编号：多层感知机 */
#define AI_ARCH_TF    1            /* 架构编号：Transformer 块 */
#define ARCH_MLP_NAME "mlp"        /* 架构的字符串名字（命令行 / 模型文件里用） */
#define ARCH_TF_NAME  "transformer"/* 同上 */

#define DEF_CTX       8            /* 默认上下文窗口长度：用前面 8 个字符预测第 9 个字符 */
#define DEF_EMB       32           /* 默认词嵌入维度 D：每个字符被表示成 32 维稠密向量 */
#define DEF_HID       128          /* 默认隐层宽度 H：MLP 里是隐层神经元数，Transformer 里是 FFN 宽度 */
#define DEF_HEADS     4            /* 默认注意力头数 A：D 必须能被 A 整除，每个头分到 D/A 维 */
#define DEF_STEPS     3000         /* 默认训练步数（一步 = 处理一个 batch 并更新一次参数） */
#define DEF_BATCH     32           /* 默认批大小：一次参数更新累积 32 个样本的梯度 */
#define DEF_LR        0.01f        /* 默认学习率：Adam 优化器的步长 */
#define DEF_TEMP      0.8f         /* 默认采样温度：小于 1 更保守，大于 1 更随机 */
#define DEF_GEN_LEN   240          /* 默认生成字符数 */
#define DEF_LOG_EVERY 100          /* 默认每多少步打印一次训练日志 */
#define DEF_DATA_DIR  "example/data"      /* 默认语料目录：自带语料、下载的数据集、模型产物统一收在 example/ 下，根目录只留源码与文档 */
#define DEF_MODEL_PATH "example/models/model.txt" /* 默认模型路径：故意用 .txt，因为它真的是一份能用记事本打开的文本；
                                             * 放在 example/models/ 里，训练产物就不会散落在项目根目录 */
#define AI_FLOATS_PER_LINE 8       /* 文本模型文件里每个数组段一行写多少个数字（改这里就能整体调宽窄） */

#define MAX_FILE_BYTES (2u * 1024u * 1024u)   /* 单个语料文件上限 2MB，防止误读巨型文件 */
#define DEF_TOTAL_BYTES (8u * 1024u * 1024u)  /* 语料总量上限 8MB，保证 CPU 上训练进度可见 */
#define MAX_DIR_DEPTH 6            /* 目录递归最大层数，防止符号链接造成无限递归 */

#define VAL_MIN_TOKENS 256         /* 验证集最少保留的 token 数，语料很小时也留出可评估样本 */
#define VAL_RATIO     0.05f        /* 验证集占比：默认从语料尾部切 5% 出来做泛化评估 */
#define EVAL_MAX_WINDOWS 512       /* 单次评估最多算多少个窗口，避免验证耗时压过训练 */

#define PROMPT_FILE_MAX 4096       /* --prompt-file 最多读 4096 字节；生成时真正用到的只有末尾 C 个字节 */

#define ADAM_B1       0.9f         /* Adam 一阶矩（梯度均值）的滑动系数 */
#define ADAM_B2       0.999f       /* Adam 二阶矩（梯度平方均值）的滑动系数 */
#define ADAM_EPS      1e-8f        /* Adam 分母的微小项，避免除零 */
#define GRAD_CLIP     5.0f         /* 梯度全局范数裁剪阈值：超过就把梯度整体缩小，抑制训练爆炸 */
#define LOSS_FLOOR    1e-9f        /* 计算 -log(p) 前给概率加的下限，避免 log(0) 变成负无穷 */
#define LN_EPS        1e-5f        /* LayerNorm 分母里加的微小项：方差为 0 时（所有输入相同）防除零 */
#define ATT_MASK      (-1e30f)     /* 因果 mask 用的"负无穷"：被屏蔽的位置打分压到这个值，softmax 后≈0 */
#define MAX_PARAMS    32           /* 一个模型最多注册多少个可训练张量（MLP 5 个，Transformer 22 个） */
#define MAX_FIELDS    (3 * MAX_PARAMS) /* 模型文件里最多有多少个数组段（每个张量写 权重/一阶矩/二阶矩 三段）*/

/* ---------------------------- 核心数据结构 ---------------------------- */

/* 数据集：把指定目录下所有文本文件按顺序拼成一条连续字节流。
 * 语言模型的本质是"预测下一个字符"，所以只要字节流连续，模型并不关心字符来自哪个文件。*/
typedef struct {
    char   **paths;            /* 已收录文件的路径数组（用于打印报告，方便核对读了哪些文件） */
    int      npaths;           /* 已收录文件个数 */
    int      cap_paths;        /* paths 数组当前容量，不够时翻倍扩容 */
    uint8_t *buf;              /* 语料字节缓冲：所有文件内容首尾相接（UTF-8 原始字节，不转码） */
    size_t   len;              /* 缓冲中已写入的字节数 */
    size_t   cap;              /* 缓冲当前容量（字节），不够时翻倍扩容 */
    size_t   limit;            /* 语料总量上限（字节），达到后停止继续读文件 */
    size_t   max_file;         /* 单个文件上限（字节），超大文件直接跳过 */
    int      files_ok;         /* 成功收录的文件数 */
    int      files_skipped;    /* 因超限/后缀不符/打不开而被跳过的文件数 */
} Dataset;

/* 分词器：字节级词表。把 0..255 的字节映射成 0..V-1 的连续 token id。
 * 只有语料里真正出现过的字节才占用 id，于是 V 常小于 256，输出层更小、训练更快。*/
typedef struct {
    int      V;                /* 词表大小 = 语料中出现过的不同字节数 */
    int32_t  b2id[256];        /* 字节 -> token id；语料中没出现过的字节为 -1 */
    uint8_t  id2b[256];        /* token id -> 字节，生成文本时用它把 id 还原成字符 */
} Tokenizer;

/* 一个可训练张量（参数）：把「参数本体 / 梯度 / Adam 一阶矩 / Adam 二阶矩」四块内存、
 * 形状、以及存盘用的段名绑成一体。
 * 为什么要这样组织：清零、缩放、裁剪、Adam 更新、存盘、加载这六件事都要"遍历全部参数"。
 * 如果每个数组各写一遍，新增一个数组就得改六处，很容易漏（本项目历史上的
 * "dx 忘记清零""id2b 忘记初始化"就是同类型的麻烦）。有了 Param 清单，
 * 这六件事都变成"一个 for 循环遍历 m->par[]"，结构与行为再也不会不同步。*/
typedef struct {
    const char *name;          /* 段名：存盘/加载时用来识别，例如 "Wq"、"lng1" */
    float      *w;             /* 参数本体（权重或偏置），元素个数 n = rows*cols */
    float      *g;             /* 梯度：与 w 同形状，一个 batch 内不断累积，不用每次清零 */
    float      *m;             /* Adam 一阶矩：梯度的滑动平均 */
    float      *v;             /* Adam 二阶矩：梯度平方的滑动平均 */
    int         rows;          /* 行数（存盘时写进段头，加载时用来校验形状是否对上） */
    int         cols;          /* 列数 */
    size_t      n;             /* 元素总数 = (size_t)rows * cols */
} Param;

/* 模型：支持两种架构（arch 字段决定用哪一套权重）。
 *   AI_ARCH_MLP ：上下文嵌入拼接 -> 全连接隐层(tanh) -> 输出层 -> softmax
 *   AI_ARCH_TF  ：词嵌入+位置嵌入 -> 多头因果自注意力 -> FFN，两处都带残差与 LayerNorm
 * 两种架构共用同一套「张量清单(par) + 梯度 + Adam 状态」，所以优化器、存盘、
 * 评估、生成这些外围代码一行都不用改，换架构只换前向/反向的实现。*/
typedef struct {
    /* ---- 结构维度 ---- */
    int      arch;             /* 架构：AI_ARCH_MLP 或 AI_ARCH_TF */
    int      C;                /* 上下文窗口长度：一次看前 C 个字符 */
    int      D;                /* 词嵌入维度：每个字符用 D 个浮点数表示 */
    int      H;                /* MLP 里是隐层神经元个数；Transformer 里是 FFN 中间层宽度 F */
    int      V;                /* 词表大小（输出层神经元个数 = 可预测的不同字符数） */
    int      A;                /* 注意力头数（只有 Transformer 用；每个头分到 D/A 维） */

    /* 词表映射（跟着模型一起存盘，这样生成时无需重新扫描语料） */
    int32_t  b2id[256];        /* 字节 -> token id，语料外的字节为 -1 */
    uint8_t  id2b[256];        /* token id -> 字节 */

    /* ---- 参数清单：通用操作（清零/缩放/裁剪/Adam/存盘/加载）只跟它打交道 ---- */
    int      nparam;           /* 已注册的张量个数 */
    Param    par[MAX_PARAMS];  /* 每个张量的名字、形状、w/g/m/v 四块内存 */

    /* ---- 以下指针都是 par[] 里某一项的别名，只为让前向/反向代码写得简短 ---- */
    /* MLP 用的 5 个张量 */
    float   *E;                /* 嵌入表：V × D，第 i 行是 token i 的稠密向量 */
    float   *W1;               /* 隐层权重：H × (C*D) */
    float   *b1;               /* 隐层偏置：H */
    float   *W2;               /* 输出层权重：V × H */
    float   *b2;               /* 输出层偏置：V */
    /* Transformer 用的张量（H 在这里被当作 FFN 宽度 F 使用） */
    float   *P;                /* 位置嵌入：C × D，告诉模型"你是第几个位置" */
    float   *Wq, *bq;          /* 查询投影：D × D 与偏置 D（每个位置算出"我要找什么"）*/
    float   *Wk, *bk;          /* 键投影  ：D × D 与偏置 D（每个位置给出"我能提供什么"）*/
    float   *Wv, *bv;          /* 值投影  ：D × D 与偏置 D（真正被加权取走的内容）*/
    float   *Wo, *bo;          /* 多头拼接后的输出投影：D × D 与偏置 D */
    float   *lng1, *lnb1;      /* 注意力子层的 LayerNorm 缩放 gamma 与平移 beta，各 D 个 */
    float   *lng2, *lnb2;      /* FFN 子层的 LayerNorm */
    float   *lngf, *lnbf;      /* 末端 LayerNorm（输出投影之前） */
    float   *Wf1, *bf1;        /* FFN 第一层（升维 D -> H）：H × D 与偏置 H */
    float   *Wf2, *bf2;        /* FFN 第二层（降维 H -> D）：D × H 与偏置 D */
    float   *Wout, *bout;      /* 输出投影（D -> V）：V × D 与偏置 V */

    int      t;                /* Adam 已执行的更新步数，用于偏差校正 */
} Model;

/* 缓存：前向传播的中间结果。反向传播要复用它们，所以必须保存下来。
 * 单独定义结构体是为了让模块之间的接口干净（只传指针，不传一堆局部数组）。
 * 分三块：共用区（两种架构都用的 ctx/logits/probs/dlogits）、MLP 专用区、
 * Transformer 专用区；申请时按 arch 只建用得到的那块，free 时统一释放即可。*/
typedef struct {
    int32_t *ctx;              /* 本次前向用到的上下文 token id：C 个（两种架构都要，反向要把梯度写回嵌入表）*/
    float   *logits;           /* 输出层原始打分：V（softmax 之前） */
    float   *probs;            /* softmax 之后的概率分布：V */
    float   *dlogits;          /* 反向临时量：损失对 logits 的梯度，V（软最大+交叉熵的导数，两种架构一样）*/

    /* ---- MLP 专用 ---- */
    float   *x;                /* 输入向量：C*D，由 C 个 token 的嵌入首尾拼接而成 */
    float   *h;                /* 隐层激活值：H（tanh 之后） */
    float   *dh;               /* 反向临时量：损失对隐层激活的梯度，H */
    float   *dpre;             /* 反向临时量：损失对隐层加权和的梯度，H */
    float   *dx;               /* 反向临时量：损失对输入向量的梯度，C*D */

    /* ---- Transformer 专用（每个缓冲都只是 C*D 或 A*C*C 这样的小数组）---- */
    float   *xe;               /* 词嵌入 + 位置嵌入：C*D（这一块的整体输入） */
    float   *a1;               /* LN1 归一化后的值：C*D（注意力的输入） */
    float   *q, *kk, *vv;      /* 查询 / 键 / 值：各 C*D */
    float   *attn;             /* 注意力权重：A*C*C（每个头一张 C×C 矩阵，已加因果 mask 与 softmax）*/
    float   *ao;               /* 各头加权求和后按头拼接：C*D */
    float   *o;                /* 再乘 Wo 加 bo 之后的注意力子层输出：C*D */
    float   *x1;               /* 残差1：xe + o，C*D */
    float   *a2;               /* LN2 归一化后的值：C*D（FFN 的输入） */
    float   *ff;               /* FFN 中间层（ReLU 之后）：C*H */
    float   *fo;               /* FFN 输出：C*D */
    float   *x2;               /* 残差2：x1 + fo，C*D（这一块的整体输出） */
    float   *hf;               /* 末端 LayerNorm 输出：D（只有最后一个位置会送去输出投影） */
    float   *lnst;             /* 三个 LayerNorm 的统计量：每个位置各存一个 mu 与一个 inv_std，3 组共 6*C 个数 */
    float   *dhf, *dx2;        /* 反向：hf 的梯度 D（只有最后一个位置非零）、x2 的梯度 C*D */
    float   *dff, *da2, *dx1;  /* 反向：FFN 中间层梯度 C*H、LN2 输入梯度 C*D、x1 的梯度 C*D */
    float   *dao, *dattn;      /* 反向：拼头梯度 C*D、注意力权重梯度 A*C*C */
    float   *dq, *dk, *dv;     /* 反向：查询/键/值 的梯度，各 C*D */
    float   *da1, *dxe;        /* 反向：LN1 输出梯度 C*D、整块输入梯度 C*D */
} Cache;

/* 命令行参数集合：main.c 解析 argv 后填进来，其它模块只读不改。*/
typedef struct {
    const char *cmd;           /* 子命令：train / gen / eval / info */
    const char *data_dir;      /* --data：语料目录（递归扫描） */
    const char *model_path;    /* --model：模型文件路径（train 输出，gen/eval/info 输入） */
    const char *init_path;     /* --init：微调时加载的已有模型（NULL = 从头训练） */
    const char *prompt;        /* --prompt：生成时的开头文本（注意：命令行传中文会被系统转码破坏） */
    int         steps;         /* --steps：训练步数 */
    int         batch;         /* --batch：批大小 */
    int         arch;          /* --arch：网络架构（AI_ARCH_MLP / AI_ARCH_TF） */
    int         heads;         /* --heads：注意力头数（只有 Transformer 用） */
    int         ctx;           /* --ctx：上下文长度 C */
    int         emb;           /* --emb：嵌入维度 D */
    int         hid;           /* --hid：隐层宽度 H（Transformer 里就是 FFN 中间层宽度） */
    int         gen_len;       /* --len：生成字符数 */
    int         seed;          /* --seed：随机种子（固定种子 = 可复现实验） */
    int         log_every;     /* --log-every：每多少步打印一次日志 */
    int         checks;        /* --checks：gradcheck 时每个张量抽查多少个下标（默认 64） */
    float       eps;           /* --eps：gradcheck 的有限差分步长（默认 0.02：差分噪声 ∝1/ε、截断误差 ∝ε²，取这两条曲线的谷底）*/
    int         no_demo;       /* --no-demo：训练结束后不打印示例生成 */
    float       lr;            /* --lr：学习率 */
    float       temp;          /* --temp：采样温度 */
    size_t      cap_bytes;     /* --cap：语料总量上限（字节） */
    size_t      max_file;      /* --max-file：单个语料文件上限（字节） */
    const char *prompt_file;   /* --prompt-file：从 UTF-8 文本文件第一行读提示词（绕开命令行编码问题） */
} AiArgs;

/* ---------------------------- util.c 提供的工具 ---------------------------- */

void  *ai_malloc(size_t size);                    /* 分配内存，失败即报错退出 */
void  *ai_calloc(size_t n, size_t size);          /* 分配内存并全部清零 */
void  *ai_realloc(void *p, size_t size);          /* 调整已分配内存的大小 */
char  *ai_strdup(const char *s);                  /* 复制字符串（自动分配内存） */
void   ai_srand(uint64_t seed);                   /* 设置随机种子 */
uint64_t ai_rand_u64(void);                       /* 取一个 64 位随机数（xorshift64*） */
uint32_t ai_rand_below(uint32_t n);               /* 取 [0, n) 内的均匀随机整数 */
float  ai_rand01(void);                           /* 取 [0, 1) 内的随机浮点数 */
double ai_now(void);                              /* 当前时间（秒），用于测速（本工具链下 clock() 就是挂钟时间） */
long   ai_file_size(const char *path);            /* 取文件字节数，失败返回 -1 */
uint8_t *ai_read_file(const char *path, size_t *out_len); /* 整体读一个文件到内存 */
void   ai_mkdir_parent(const char *path);         /* 逐级创建文件路径上的目录（已存在则忽略）*/

/* ---------------------------- data.c 提供的功能 ---------------------------- */

void   dataset_init(Dataset *ds, size_t limit);   /* 初始化数据集（空缓冲 + 容量上限） */
int    dataset_scan(Dataset *ds, const char *root);/* 递归扫描 root 目录，收集文本文件内容 */
void   dataset_report(const Dataset *ds);         /* 打印"读了多少文件 / 多少字节 / 跳过多少" */
void   dataset_free(Dataset *ds);                 /* 释放数据集占用的全部内存 */

/* ---------------------------- token.c 提供的功能 ---------------------------- */

void   tok_build(Tokenizer *tk, const uint8_t *buf, size_t len, int verbose); /* 统计语料字节，构建词表 */
void   tok_encode(const Tokenizer *tk, const uint8_t *buf, size_t len, int32_t *ids); /* 字节->id */
void   tok_decode(const Tokenizer *tk, const int32_t *ids, int n, char *out); /* id->字节字符串 */
int    tok_clamp(const Tokenizer *tk, int id);    /* 把可能越界的 id 夹回合法范围 */

/* ---------------------------- model.c 提供的功能 ---------------------------- */

Model  *ai_model_new(int arch, int V, int C, int D, int H, int heads, const Tokenizer *tk); /* 新建并随机初始化模型 */
void    ai_model_free(Model *m);                  /* 释放模型全部内存 */
size_t  ai_model_params(const Model *m);          /* 统计可训练参数总量（个） */
const char *ai_arch_name(int arch);               /* 架构编号 -> 可读名字（"mlp" / "transformer"）*/
int     ai_arch_parse(const char *s);             /* 架构名字 -> 编号，不认识返回 -1 */
Cache  *ai_cache_new(const Model *m);             /* 按模型维度申请前向/反向缓存 */
void    ai_cache_free(Cache *c);                  /* 释放缓存 */
void    ai_forward(const Model *m, Cache *c, const int32_t *ctx); /* 前向传播：算出概率分布 */
float   ai_backward(Model *m, Cache *c, int target);         /* 反向传播：累积梯度并返回损失 */
void    ai_zero_grads(Model *m);                  /* 把所有梯度数组清零（每个 batch 开头调用） */
void    ai_scale_grads(Model *m, float s);        /* 所有梯度乘以系数 s（用于按批大小取平均） */
float   ai_clip_grads(Model *m, float max_norm);  /* 梯度全局范数裁剪，返回实际使用的缩放系数 */
void    ai_adam_step(Model *m, float lr);         /* 用 Adam 算法按梯度更新一次参数 */
int     ai_model_save(const Model *m, const char *path); /* 把模型（词表+权重+Adam 状态）写成纯文本文件 */
Model  *ai_model_load(const char *path);          /* 从纯文本文件读回模型，失败返回 NULL */
int     ai_model_byte2id(const Model *m, uint8_t b); /* 字节->id，未知字节回退到一个合法 id */
void    ai_softmax(const float *z, float *p, int n); /* 数值稳定的 softmax：打分 -> 概率分布（MLP 与 Transformer 共用）*/
int     ai_sample(const float *logits, int V, float temp); /* 按温度从 logits 采样一个 token */

/* ---------------------------- tf.c 提供的功能（Transformer 块） ---------------------------- */

void    tf_forward(const Model *m, Cache *c, const int32_t *ctx); /* 单块 Transformer 前向 */
float   tf_backward(Model *m, Cache *c, int target);              /* 单块 Transformer 反向（累积梯度）*/

/* ---------------------------- train.c 提供的功能 ---------------------------- */

int  train_run(const AiArgs *a);                   /* 训练：扫语料 -> 建词表 -> 训练 -> 存盘 -> 试生成 */
int  gen_run(const AiArgs *a);                     /* 生成：加载模型，按提示词续写文本 */
int  eval_run(const AiArgs *a);                    /* 评估：在语料上算平均损失/困惑度/准确率 */
int  info_run(const AiArgs *a);                    /* 查看：打印模型结构和参数量 */
int  gradcheck_run(const AiArgs *a);               /* 梯度校验：用有限差分证明反向传播算得对 */

#endif                             /* AI_H 结束 */

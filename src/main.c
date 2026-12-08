/* ============================================================================
 * main.c —— 入口层：命令行解析与子命令分发
 * ----------------------------------------------------------------------------
 * 平台对外只有一个可执行文件 ai.exe，用子命令区分五种工作：
 *   ai train  --data <目录> [选项]      扫描语料 -> 建词表 -> 训练 -> 存盘 -> 试生成
 *   ai gen    --model <文件> [选项]     加载模型，按提示词续写
 *   ai eval   --model <文件> --data <目录>  在语料上算损失/困惑度/命中率
 *   ai info   --model <文件>            查看模型结构与参数量
 *   ai gradcheck [选项]                 用有限差分验证反向传播的梯度算得对不对
 * 所有选项都带默认值，所以"零参数也能跑通"（例如直接 `ai train` 会读 example/data 目录）。
 * 架构用 --arch 选：mlp（默认，也保证老命令产物不变）或 transformer（单块因果自注意力）。
 * ============================================================================ */
#include "ai.h"                    /* 公共声明：AiArgs 结构与各子命令原型 */
#ifdef _WIN32
#  include <windows.h>              /* 只为把 Windows 控制台代码页设成 UTF-8，保证中文不乱码 */
#endif

/* ----------------------------------------------------------------------------
 * 零、让控制台说 UTF-8：源码与字符串常量都是 UTF-8，若控制台按 GBK 解释就会乱码。
 *     非 Windows 平台不需要这一步（Linux/macOS 终端本来就是 UTF-8）。
 * ---------------------------------------------------------------------------- */
static void setup_console(void)
{
#ifdef _WIN32
    SetConsoleOutputCP(65001);         /* 输出代码页 65001 = UTF-8 */
    SetConsoleCP(65001);               /* 输入代码页也设为 UTF-8，保持一致 */
#endif
}

/* ----------------------------------------------------------------------------
 * 一、帮助信息：把"怎么用"讲清楚，避免用户猜参数
 * ---------------------------------------------------------------------------- */
static void usage(const char *exe)
{
    printf("从零开始的纯 C CPU AI 训练平台（字符级语言模型）\n\n"); /* 标题 */
    printf("用法：\n");                                          /* 分节 */
    printf("  %s train [--data <目录>] [--model <文件>] [--init <文件>] [--steps N] [--batch N] [--lr X]\n", exe); /* train 用法 */
    printf("         [--arch mlp|transformer] [--heads N] [--ctx N] [--emb N] [--hid N] [--ffn N]\n");
    printf("         [--seed N] [--log-every N] [--cap MB] [--max-file MB] [--no-demo]\n");
    printf("  %s gen   [--model <文件>] [--prompt \"文本\"] [--prompt-file <文件>] [--len N] [--temp T] [--seed N]\n", exe); /* gen 用法 */
    printf("  %s eval  [--model <文件>] [--data <目录>] [--cap MB] [--max-file MB]\n", exe);         /* eval 用法 */
    printf("  %s info  [--model <文件>]\n", exe);                                                     /* info 用法 */
    printf("  %s gradcheck [--arch mlp|transformer] [--ctx N] [--emb N] [--hid N] [--heads N]\n", exe); /* 梯度校验用法 */
    printf("              [--checks N] [--eps X] [--seed N]  用有限差分验证反向传播算得对不对\n\n");
    printf("选项说明：\n");                                       /* 分节 */
    printf("  --data <路径>   训练语料路径：可以是目录（递归读取其中的文本类文件），\n");
    printf("                  也可以是单个文本文件（默认 data 目录）\n");
    printf("  --model <文件>  模型文件路径（默认 %s；纯文本格式，可以直接打开看）\n", DEF_MODEL_PATH);
    printf("  --init <文件>   微调：以已有模型为起点继续训练（结构/词表/Adam 状态都以它为准）\n");
    printf("  --steps N       训练步数（默认 %d，一步 = 一个 batch 的参数更新）\n", DEF_STEPS);
    printf("  --batch N       批大小（默认 %d，一次参数更新累积多少样本的梯度）\n", DEF_BATCH);
    printf("  --lr X          学习率（默认 %.4f）\n", (double)DEF_LR);
    printf("  --ctx N         上下文长度 C（默认 %d，用前 N 个字符预测下一个）\n", DEF_CTX);
    printf("  --emb N         嵌入维度 D（默认 %d）\n", DEF_EMB);
    printf("  --hid N         隐层宽度 H（默认 %d；在 transformer 里它就是 FFN 中间层宽度）\n", DEF_HID);
    printf("  --arch NAME     网络架构：mlp（默认，全连接）或 transformer（单块因果自注意力）\n");
    printf("  --heads N       注意力头数 A（默认 %d，只有 transformer 用；D 必须能被 A 整除）\n", DEF_HEADS);
    printf("  --ffn N         transformer 的 FFN 中间层宽度（等价于 --hid，写法二选一）\n");
    printf("  --seed N        随机种子（默认 1234，固定种子可复现）\n");
    printf("  --checks N      gradcheck 时每个张量抽查多少个下标（默认 64，越多样本越可信）\n");
    printf("  --eps X         gradcheck 的有限差分步长（默认 0.02）\n");
    printf("  --log-every N   每 N 步打印一次训练日志（默认 %d）\n", DEF_LOG_EVERY);
    printf("  --cap MB        语料总量上限（MB，默认 %d）\n", (int)(DEF_TOTAL_BYTES / (1024u * 1024u)));
    printf("  --max-file MB   单个语料文件上限（MB，默认 %d，超过就跳过该文件）\n", (int)(MAX_FILE_BYTES / (1024u * 1024u)));
    printf("  --prompt \"文本\" 生成时的提示词（默认空，即凭空生成）\n");
    printf("  --prompt-file <文件> 从 UTF-8 文本文件取第一行当提示词（中文等非 ASCII 提示词请用这个）\n");
    printf("  --len N         生成字符数（默认 %d）\n", DEF_GEN_LEN);
    printf("  --temp T        采样温度（默认 %.2f；0 表示贪心，越大越随机）\n", (double)DEF_TEMP);
    printf("  --no-demo       训练结束后不做示例生成\n");
    printf("  说明：模型文件是纯文本（%s），记事本就能打开；里面的数字就是一个个权重，\n", AI_FMT_ID);
    printf("        每个数组段一行写 %d 个，段头是「段名 行数 列数」。\n\n", AI_FLOATS_PER_LINE);
    printf("示例：\n");                                           /* 分节 */
    printf("  %s train --data data --steps 2000\n", exe);          /* 训练示例 */
    printf("  %s train --data data --model base.txt --steps 5000 --no-demo\n", exe); /* 预训练示例 */
    printf("  %s train --data data2 --init base.txt --model tuned.txt --lr 0.002 --steps 500\n", exe); /* 微调示例 */
    printf("  %s train --arch transformer --heads 4 --steps 2000\n", exe);                          /* Transformer 示例 */
    printf("  %s gradcheck --arch transformer --checks 16\n", exe);                                 /* 梯度校验示例 */
    printf("  %s gen --prompt \"AI\" --len 200 --temp 0.7\n", exe); /* 生成示例 */
    printf("  %s gen --model tang.txt --prompt-file prompt.txt --len 200\n", exe); /* 中文提示词示例 */
    printf("  %s eval --data data\n", exe);                        /* 评估示例 */
    printf("  %s info\n", exe);                                    /* 查看示例 */
}

/* ----------------------------------------------------------------------------
 * 二、命令行解析：先填默认值，再按"选项名 + 值"逐对覆盖
 * ---------------------------------------------------------------------------- */
static void set_defaults(AiArgs *a)
{
    a->cmd         = NULL;                 /* 子命令，稍后由 argv[1] 决定 */
    a->data_dir    = DEF_DATA_DIR;         /* 默认语料目录（example/data） */
    a->model_path  = DEF_MODEL_PATH;       /* 默认模型文件（纯文本） */
    a->init_path   = NULL;                 /* 默认从头训练（不加载已有模型） */
    a->prompt      = NULL;                 /* 默认无提示词 */
    a->prompt_file = NULL;                 /* 默认不从文件读提示词 */
    a->steps       = DEF_STEPS;            /* 默认训练步数 */
    a->batch       = DEF_BATCH;            /* 默认批大小 */
    a->arch        = AI_ARCH_MLP;          /* 默认架构还是 MLP：这样老的命令行产物一字不差 */
    a->heads       = DEF_HEADS;            /* 默认注意力头数（只有 Transformer 用） */
    a->checks      = 64;                   /* gradcheck 默认每个张量抽查 64 个下标 */
    a->eps         = 0.02f;               /* gradcheck 默认有限差分步长（见 ai.h 里为什么是这个值）*/
    a->ctx         = DEF_CTX;              /* 默认上下文长度 */
    a->emb         = DEF_EMB;              /* 默认嵌入维度 */
    a->hid         = DEF_HID;              /* 默认隐层宽度 */
    a->gen_len     = DEF_GEN_LEN;          /* 默认生成长度 */
    a->seed        = 1234;                 /* 默认随机种子 */
    a->log_every   = DEF_LOG_EVERY;        /* 默认日志间隔 */
    a->no_demo     = 0;                    /* 默认做完训练会演示生成 */
    a->lr          = DEF_LR;               /* 默认学习率 */
    a->temp        = DEF_TEMP;             /* 默认采样温度 */
    a->cap_bytes   = DEF_TOTAL_BYTES;      /* 默认语料上限 */
    a->max_file    = MAX_FILE_BYTES;       /* 默认单文件上限 */
}

/* 解析 argv：解析成功返回 0，参数有问题返回 -1（由 main 决定是否打印帮助）。*/
static int parse_args(int argc, char **argv, AiArgs *a)
{
    set_defaults(a);                                  /* 第一步永远是填默认值 */
    if (argc < 2) return -1;                           /* 一个参数都没给：让 main 打印帮助 */
    if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) return -1; /* 显式求帮助 */
    if (argv[1][0] == '-') return -1;                  /* 第一个位置必须是子命令名，不能是选项 */
    a->cmd = argv[1];                                  /* 记录子命令 */

    for (int i = 2; i < argc; ++i) {                   /* 从第 3 个参数开始遍历所有选项 */
        const char *o = argv[i];                       /* 当前选项名 */
        /* 需要"跟一个值"的选项：检查后面是否还有参数，避免越界读取 argv */
        if (strcmp(o, "--data") == 0 && i + 1 < argc) { a->data_dir = argv[++i]; continue; }   /* 语料目录 */
        if (strcmp(o, "--model") == 0 && i + 1 < argc) { a->model_path = argv[++i]; continue; }/* 模型文件 */
        if (strcmp(o, "--init") == 0 && i + 1 < argc) { a->init_path = argv[++i]; continue; }  /* 微调起点模型 */
        if (strcmp(o, "--prompt") == 0 && i + 1 < argc) { a->prompt = argv[++i]; continue; }   /* 提示词 */
        if (strcmp(o, "--prompt-file") == 0 && i + 1 < argc) { a->prompt_file = argv[++i]; continue; } /* 提示词来自文件 */
        if (strcmp(o, "--steps") == 0 && i + 1 < argc) { a->steps = atoi(argv[++i]); continue; }   /* 训练步数 */
        if (strcmp(o, "--batch") == 0 && i + 1 < argc) { a->batch = atoi(argv[++i]); continue; }   /* 批大小 */
        if (strcmp(o, "--arch") == 0 && i + 1 < argc) {                                           /* 选架构 */
            a->arch = ai_arch_parse(argv[++i]);                                                   /* 名字 -> 编号 */
            if (a->arch < 0) {                                                                    /* 不认识的名字 */
                fprintf(stderr, "[args] 不认识的架构：%s（可选 %s / %s）\n", argv[i], ARCH_MLP_NAME, ARCH_TF_NAME);
                return -1;                                                                        /* 参数非法，交给 main 打帮助 */
            }
            continue;                                                                             /* 继续解析 */
        }
        if (strcmp(o, "--heads") == 0 && i + 1 < argc) { a->heads = atoi(argv[++i]); continue; }   /* 注意力头数 */
        if (strcmp(o, "--ffn") == 0 && i + 1 < argc) { a->hid = atoi(argv[++i]); continue; }       /* FFN 宽度 = --hid */
        if (strcmp(o, "--checks") == 0 && i + 1 < argc) { a->checks = atoi(argv[++i]); continue; } /* gradcheck 抽查个数 */
        if (strcmp(o, "--eps") == 0 && i + 1 < argc) { a->eps = (float)atof(argv[++i]); continue; }/* gradcheck 步长 */
        if (strcmp(o, "--lr") == 0 && i + 1 < argc) { a->lr = (float)atof(argv[++i]); continue; }  /* 学习率 */
        if (strcmp(o, "--ctx") == 0 && i + 1 < argc) { a->ctx = atoi(argv[++i]); continue; }       /* 上下文长度 */
        if (strcmp(o, "--emb") == 0 && i + 1 < argc) { a->emb = atoi(argv[++i]); continue; }       /* 嵌入维度 */
        if (strcmp(o, "--hid") == 0 && i + 1 < argc) { a->hid = atoi(argv[++i]); continue; }       /* 隐层宽度 */
        if (strcmp(o, "--seed") == 0 && i + 1 < argc) { a->seed = atoi(argv[++i]); continue; }     /* 随机种子 */
        if (strcmp(o, "--log-every") == 0 && i + 1 < argc) { a->log_every = atoi(argv[++i]); continue; } /* 日志间隔 */
        if (strcmp(o, "--len") == 0 && i + 1 < argc) { a->gen_len = atoi(argv[++i]); continue; }   /* 生成长度 */
        if (strcmp(o, "--temp") == 0 && i + 1 < argc) { a->temp = (float)atof(argv[++i]); continue; } /* 采样温度 */
        if (strcmp(o, "--cap") == 0 && i + 1 < argc) {                                            /* 语料上限（MB）*/
            double mb = atof(argv[++i]);                                                          /* 读 MB 数 */
            a->cap_bytes = (size_t)(mb * 1024.0 * 1024.0);                                        /* 换算成字节 */
            continue;                                                                             /* 继续解析 */
        }
        if (strcmp(o, "--max-file") == 0 && i + 1 < argc) {                                       /* 单文件上限（MB）*/
            double mb = atof(argv[++i]);                                                          /* 读 MB 数 */
            a->max_file = (size_t)(mb * 1024.0 * 1024.0);                                         /* 换算成字节 */
            continue;                                                                             /* 继续解析 */
        }
        if (strcmp(o, "--no-demo") == 0) { a->no_demo = 1; continue; } /* 开关型选项：无值 */
        fprintf(stderr, "[args] 未知选项：%s（用 --help 查看用法）\n", o); /* 提示未知选项 */
        return -1;                                     /* 参数非法 */
    }

    /* 参数合法性检查：数值必须是正数，否则训练/采样会出问题 */
    if (a->steps < 1) a->steps = 1;                    /* 至少训练一步 */
    if (a->batch < 1) a->batch = 1;                    /* 批大小至少 1 */
    if (a->ctx < 1 || a->ctx > 4096) a->ctx = DEF_CTX; /* 上下文长度越界时回退默认值 */
    if (a->emb < 1 || a->emb > 4096) a->emb = DEF_EMB; /* 嵌入维度越界时回退默认值 */
    if (a->hid < 1 || a->hid > 65536) a->hid = DEF_HID;/* 隐层宽度越界时回退默认值 */
    if (a->gen_len < 1) a->gen_len = DEF_GEN_LEN;      /* 生成长度至少 1 */
    if (a->log_every < 1) a->log_every = DEF_LOG_EVERY;/* 日志间隔至少 1 */
    if (a->cap_bytes < 64u * 1024u) a->cap_bytes = DEF_TOTAL_BYTES; /* 上限太小则回退默认 */
    if (a->max_file < 64u * 1024u) a->max_file = MAX_FILE_BYTES;    /* 单文件上限太小则回退默认 */
    if (a->max_file > a->cap_bytes) a->max_file = a->cap_bytes;     /* 单文件上限不该超过总量上限 */
    if (a->heads < 1) a->heads = DEF_HEADS;                     /* 头数至少 1 */
    if (a->checks < 1) a->checks = 64;                          /* gradcheck 抽查数至少 1 */
    if (a->eps <= 0.0f) a->eps = 0.02f;                      /* 步长必须为正 */
    if (a->arch == AI_ARCH_TF && a->emb % a->heads != 0) {       /* 多头必须能均分嵌入维度 */
        fprintf(stderr, "[args] --emb %d 不能被 --heads %d 整除，无法均分给各注意力头\n",
                a->emb, a->heads);                                  /* 报清楚是哪两个数冲突 */
        return -1;                                              /* 参数非法 */
    }
    return 0;                                          /* 解析成功 */
}

/* ----------------------------------------------------------------------------
 * 三、main：分发子命令
 * ---------------------------------------------------------------------------- */
int main(int argc, char **argv)
{
    AiArgs a;                                          /* 参数集合 */
    setup_console();                                   /* 先把控制台切成 UTF-8，中文才不会乱码 */
    if (parse_args(argc, argv, &a) != 0) {              /* 解析失败或用 -h 请求帮助 */
        usage(argv[0]);                                /* 打印用法 */
        return 1;                                      /* 以错误码退出（便于脚本判断）*/
    }

    printf("=== 从零开始的纯 C CPU AI 训练平台 ===\n"); /* 运行时横幅 */
    if (strcmp(a.cmd, "train") == 0) return train_run(&a); /* 训练子命令 */
    if (strcmp(a.cmd, "gen") == 0) return gen_run(&a);     /* 生成子命令 */
    if (strcmp(a.cmd, "eval") == 0) return eval_run(&a);   /* 评估子命令 */
    if (strcmp(a.cmd, "info") == 0) return info_run(&a);   /* 查看子命令 */
    if (strcmp(a.cmd, "gradcheck") == 0) return gradcheck_run(&a); /* 梯度校验子命令 */

    fprintf(stderr, "[args] 未知子命令：%s\n", a.cmd);  /* 其它名字无法识别 */
    usage(argv[0]);                                    /* 打印用法帮助用户纠正 */
    return 1;                                          /* 以错误码退出 */
}

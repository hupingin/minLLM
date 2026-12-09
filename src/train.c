/* ============================================================================
 * train.c —— 训练层：训练循环、文本生成、模型评估
 * ----------------------------------------------------------------------------
 * 一个 batch 的完整节奏（理解这一小段，就理解了所有深度学习训练的骨架）：
 *
 *   1. 梯度清零        —— 上一轮的梯度不能留到这一轮
 *   2. 前向传播 N 次   —— 每个样本算出概率分布，得到损失
 *   3. 反向传播 N 次   —— 每个样本把梯度"累积"到参数上（不立刻更新）
 *   4. 梯度取平均      —— 除以 batch，让学习率与 batch 大小解耦
 *   5. 梯度裁剪        —— 防止个别样本把参数推飞
 *   6. Adam 更新一次   —— 用累积的梯度更新全部参数
 *
 * 另外本文件还实现：验证集评估（判断是否在"死记硬背"）、温度采样生成、
 * 以及 gradcheck（用有限差分给反向传播做体检，手写反向传播时最好用的"单元测试"）。
 * ============================================================================ */
#include "ai.h"                    /* 公共声明 */

/* ----------------------------------------------------------------------------
 * 一、评估：在一段 token 上抽样窗口，算平均损失、困惑度与命中率
 * ----------------------------------------------------------------------------
 *   · 平均损失 = 交叉熵均值，越低越好；
 *   · 困惑度 PPL = e^(平均损失)，可理解为"模型在多少个字符之间犹豫"；
 *   · 命中率 = 概率最大的那个字符恰好是正确字符的比例（贪心预测准确率）。
 * 注意：只抽样最多 EVAL_MAX_WINDOWS 个窗口，否则大语料上的验证会拖慢训练。
 * ---------------------------------------------------------------------------- */
static void eval_region(const Model *m, Cache *c, const int32_t *ids, size_t count,
                        float *avg_loss, float *avg_acc)
{
    int C = m->C;                                      /* 上下文长度 */
    if (count <= (size_t)C + 1) {                      /* 样本太短，无法构成一个窗口 */
        *avg_loss = 0.0f;                              /* 没有可评估内容 */
        *avg_acc = 0.0f;                               /* 同上 */
        return;                                        /* 直接返回 */
    }
    size_t windows = count - (size_t)C;                /* 可用的滑动窗口数量 = token 数 - C */
    size_t stride = windows / EVAL_MAX_WINDOWS;        /* 采样步长：窗口太多时跳着取 */
    if (stride < 1) stride = 1;                        /* 至少为 1，保证步长合法 */

    int32_t *ctx = (int32_t *)ai_malloc(sizeof(int32_t) * (size_t)C); /* 组装窗口用的上下文缓冲 */
    double loss_sum = 0.0;                             /* 损失累加（用 double 提升精度）*/
    int    correct = 0;                                /* 贪心预测正确的窗口数 */
    int    total = 0;                                  /* 统计了多少个窗口 */

    for (size_t i = 0; i + (size_t)C < count; i += stride) { /* 按步长遍历窗口起点 */
        for (int k = 0; k < C; ++k) ctx[k] = ids[i + (size_t)k]; /* 填入 C 个上下文 id */
        ai_forward(m, c, ctx);                         /* 前向：得到概率分布 */
        int target = ids[i + (size_t)C];               /* 第 C+1 个 token 就是正确答案（词表内，无需保护）*/
        loss_sum += (double)(-logf(c->probs[target] + LOSS_FLOOR)); /* 累加交叉熵 */
        int best = 0;                                  /* 贪心预测：假设 0 号概率最大 */
        for (int v = 1; v < m->V; ++v) if (c->probs[v] > c->probs[best]) best = v; /* 找最大概率 token */
        if (best == target) correct++;                 /* 猜对了就计数 */
        total++;                                       /* 窗口数加一 */
    }

    free(ctx);                                         /* 释放临时缓冲 */
    *avg_loss = total ? (float)(loss_sum / total) : 0.0f; /* 平均损失 */
    *avg_acc  = total ? (float)correct / (float)total : 0.0f; /* 命中率 */
}

/* ----------------------------------------------------------------------------
 * 二、文本生成：自回归采样（把刚生成的字符当作下一步的输入）
 * ---------------------------------------------------------------------------- */

/* 从 UTF-8 文本文件里读提示词：只取"第一行"，这样语义最直白。
 * 为什么需要它：Windows 下命令行参数会被系统按本地代码页（中文系统是 GBK）转码，
 * 中文提示词传到 main() 时已经不是 UTF-8 了，喂给字节级模型就是一串乱码。
 * 把提示词写进文件按字节读，就能保证拿到的是文件里原本的 UTF-8 字节。 */
static char *read_prompt_file(const char *path)
{
    FILE *fp = fopen(path, "rb");                      /* 二进制方式打开：不做任何换行/编码转换 */
    if (fp == NULL) {                                  /* 打不开就报错返回 */
        fprintf(stderr, "[gen] 无法打开提示词文件：%s\n", path);
        return NULL;                                   /* 用 NULL 告诉调用者失败 */
    }
    char *buf = (char *)ai_malloc(PROMPT_FILE_MAX + 1); /* 提示词缓冲（生成时只会用到最后 C 个字节，够长即可）*/
    size_t n = fread(buf, 1, PROMPT_FILE_MAX, fp);     /* 一次读入最多 PROMPT_FILE_MAX 字节 */
    fclose(fp);                                        /* 读完立刻关闭文件 */

    size_t w = 0;                                      /* 处理后的长度 */
    size_t i = 0;                                      /* 读指针 */
    if (n >= 3 && (unsigned char)buf[0] == 0xEF && (unsigned char)buf[1] == 0xBB
        && (unsigned char)buf[2] == 0xBF) {            /* 跳过 UTF-8 BOM 这三个字节 */
        i = 3;                                         /* BOM 不是正文，直接跳过去 */
    }
    for (; i < n; ++i) {                               /* 逐字节筛选 */
        if (buf[i] == '\n') break;                     /* 遇到第一个换行就停：只取第一行 */
        if (buf[i] == '\r') continue;                  /* 丢掉 Windows 回车符，避免混进提示词 */
        buf[w++] = buf[i];                             /* 其余字节原样保留 */
    }
    while (w > 0 && buf[w - 1] == ' ') --w;            /* 去掉行尾多余空格（复制粘贴常见）*/
    buf[w] = '\0';                                     /* 补字符串结尾 */
    return buf;                                        /* 调用者负责 free */
}

static void generate_text(const Model *m, const char *prompt, int nchars, float temp, char *out)
{
    int C = m->C;                                      /* 上下文长度 */
    int32_t *ctx = (int32_t *)ai_malloc(sizeof(int32_t) * (size_t)C); /* 当前上下文窗口 */
    const unsigned char *pb = (const unsigned char *)prompt; /* 把提示词按字节看待（UTF-8 友好）*/
    size_t plen = prompt ? strlen(prompt) : 0;         /* 提示词字节数 */

    int pad_id = ai_model_byte2id(m, (uint8_t)'\n');   /* 空位用换行补：等价于告诉模型"这里是文本/一行的开头" */
    for (int i = 0; i < C; ++i) ctx[i] = pad_id;       /* 整个窗口先铺满换行 */
    if (plen > 0) {                                    /* 若提示词非空 */
        size_t take = plen < (size_t)C ? plen : (size_t)C;  /* 最多取最后 C 个字节 */
        size_t start = plen - take;                    /* 起始位置 */
        for (size_t i = 0; i < take; ++i) {            /* 逐字节映射成 id */
            ctx[C - (int)take + (int)i] = ai_model_byte2id(m, pb[start + i]); /* 对齐到窗口尾部 */
        }
    }

    Cache *c = ai_cache_new(m);                        /* 生成同样需要前向缓存 */
    for (int i = 0; i < nchars; ++i) {                 /* 逐字符生成 */
        ai_forward(m, c, ctx);                         /* 前向：得到下一个字符的概率分布 */
        int id = ai_sample(c->logits, m->V, temp);     /* 按温度采样一个 token */
        out[i] = (char)m->id2b[id];                    /* id 还原成字节写入结果 */
        for (int k = 0; k < C - 1; ++k) ctx[k] = ctx[k + 1]; /* 窗口整体左移一格 */
        ctx[C - 1] = id;                               /* 把新字符放到窗口末尾 */
    }
    out[nchars] = '\0';                                /* 补字符串结尾 */

    ai_cache_free(c);                                  /* 释放缓存 */
    free(ctx);                                         /* 释放上下文缓冲 */
}

/* ----------------------------------------------------------------------------
 * 三、训练主流程
 * ---------------------------------------------------------------------------- */
int train_run(const AiArgs *a)
{
    double   t0 = ai_now();                           /* 记录开始时刻（挂钟时间，见 util.c 的说明）*/

    /* ---- 步骤 1：准备数据 ---- */
    Dataset ds;                                        /* 数据集结构体（栈上分配，内部缓冲在堆上）*/
    dataset_init(&ds, a->cap_bytes);                   /* 初始化并设置总量上限 */
    ds.max_file = a->max_file;                         /* 单文件上限由命令行决定 */
    if (dataset_scan(&ds, a->data_dir) != 0) return 1; /* 扫描失败（目录不存在）直接返回 */
    dataset_report(&ds);                               /* 打印收录情况 */

    /* ---- 步骤 2：分词（字节 -> id）与建模 ---- */
    /* 两条路径共用同一套后续流程，只有一个关键差别：
     *   从头训练：用「新语料」统计词表，再按新词表随机初始化模型；
     *   微调     ：加载已有模型，直接使用「模型自带的词表」编码新语料（结构以模型为准）。*/
    Model *m = NULL;                                   /* 模型指针（两条路径之一负责赋值）*/
    int32_t *ids = (int32_t *)ai_malloc(sizeof(int32_t) * ds.len); /* 语料对应的 id 序列 */
    if (a->init_path != NULL) {                        /* ===== 路径 A：微调（继续训练）===== */
        m = ai_model_load(a->init_path);               /* 读回已有模型的权重、词表与 Adam 状态 */
        if (m == NULL) { free(ids); dataset_free(&ds); return 1; } /* 加载失败则清理退出 */
        printf("[train] 微调模式：起点模型 %s（架构 %s，C=%d D=%d H=%d V=%d，Adam 已更新 %d 步）\n",
               a->init_path, ai_arch_name(m->arch), m->C, m->D, m->H, m->V, m->t); /* 报告复用到的结构与进度 */
        if (a->ctx != m->C || a->emb != m->D || a->hid != m->H) { /* 命令行结构与模型不一致时提醒 */
            printf("[train] 注意：--ctx/--emb/--hid 在微调模式下无效，结构以起点模型为准\n");
        }
        if (a->arch != m->arch || (m->arch == AI_ARCH_TF && a->heads != m->A)) { /* 命令行选的架构/头数与起点模型不一致 */
            printf("[train] 注意：--arch/--heads 在微调模式下无效，架构与头数以起点模型为准\n");
        }
        size_t unknown = 0;                            /* 统计新语料里"预训练词表没见过的字节"个数 */
        for (size_t i = 0; i < ds.len; ++i) {          /* 逐字节按模型的 b2id 映射 */
            if (m->b2id[ds.buf[i]] < 0) ++unknown;     /* b2id 为 -1 说明该字节不在预训练词表内 */
            ids[i] = ai_model_byte2id(m, ds.buf[i]);   /* 未知字节由该函数回退成空格 */
        }
        printf("[train] 词表覆盖率：%zu/%zu 字节命中预训练词表（%.2f%%），%zu 字节将回退成空格\n",
               ds.len - unknown, ds.len,
               ds.len ? 100.0 * (double)(ds.len - unknown) / (double)ds.len : 0.0, unknown);
    } else {                                           /* ===== 路径 B：从头训练 ===== */
        Tokenizer tk;                                  /* 分词器（只在从头训练时构建）*/
        tok_build(&tk, ds.buf, ds.len, 1);             /* 统计字节频率并建立词表（顺便打印词表概况）*/
        tok_encode(&tk, ds.buf, ds.len, ids);          /* 按新词表编码 */
        m = ai_model_new(a->arch, tk.V, a->ctx, a->emb, a->hid, a->heads, &tk); /* 新建模型并随机初始化 */
    }

    /* 语料太短连一个训练窗口都凑不出来就报错（窗口长度以模型为准，微调时模型可能更大）*/
    if (ds.len < (size_t)(m->C + 2)) {                 /* 需要至少 C+2 个 token 才能切出 x 与 y */
        fprintf(stderr, "[train] 语料不足：至少需要 %d 字节，当前 %zu\n", m->C + 2, ds.len);
        ai_model_free(m); free(ids); dataset_free(&ds); /* 清理 */
        return 1;                                      /* 报错退出 */
    }

    /* ---- 步骤 3：切分训练集与验证集 ---- */
    size_t n_val = (size_t)((float)ds.len * VAL_RATIO); /* 按比例切验证集 */
    if (n_val < (size_t)VAL_MIN_TOKENS) n_val = (size_t)VAL_MIN_TOKENS;  /* 至少留够最小样本数 */
    if (n_val > ds.len / 2) n_val = ds.len / 2;        /* 至多留一半，防止语料极小时训练集为空 */
    size_t n_train = ds.len - n_val;                   /* 其余作为训练集 */
    printf("[train] 训练 token %zu 个，验证 token %zu 个\n", n_train, n_val); /* 报告切分结果 */

    /* ---- 步骤 4：准备缓存并打印模型概要 ---- */
    Cache *c = ai_cache_new(m);                         /* 前向/反向缓存 */
    printf("[train] 架构：%s%s\n", ai_arch_name(m->arch),
           m->arch == AI_ARCH_TF ? "（单块因果自注意力 + 前馈网络）" : "（嵌入拼接 + 单隐层全连接）");
    printf("[train] 模型：上下文 %d，嵌入 %d，%s %d，词表 %d，参数 %zu 个（约 %.1f KB）\n",
           m->C, m->D, m->arch == AI_ARCH_TF ? "FFN" : "隐层", m->H, m->V, ai_model_params(m),
           (double)ai_model_params(m) * 4.0 / 1024.0); /* 参数按 float(4 字节) 估算占用 */
    printf("[train] 训练：%d 步，批大小 %d，学习率 %.4f，随机种子 %d\n",
           a->steps, a->batch, (double)a->lr, a->seed); /* 打印超参数，便于复现实验 */

    ai_srand((uint64_t)a->seed);                       /* 固定随机种子：批采样可复现 */

    int32_t *ctx = (int32_t *)ai_malloc(sizeof(int32_t) * (size_t)m->C); /* 组装训练窗口 */

    /* ---- 步骤 5：训练循环 ---- */
    float ema_loss = 0.0f;                             /* 损失的指数滑动平均，让日志更平滑 */
    double t_start = ai_now();                         /* 本阶段计时起点（算吞吐）*/
    for (int step = 1; step <= a->steps; ++step) {     /* 逐"步"训练 */
        ai_zero_grads(m);                              /* 1. 清空上一轮的梯度 */

        float batch_loss = 0.0f;                       /* 本 batch 的损失总和 */
        for (int b = 0; b < a->batch; ++b) {           /* 2~3. 逐样本前向 + 反向 */
            size_t start = ai_rand_below((uint32_t)(n_train - (size_t)m->C)); /* 随机选一个窗口起点 */
            for (int k = 0; k < m->C; ++k) ctx[k] = ids[start + (size_t)k];   /* 填入上下文 */
            ai_forward(m, c, ctx);                     /* 前向：算概率分布 */
            batch_loss += ai_backward(m, c, ids[start + (size_t)m->C]);       /* 反向：累积梯度并累计损失 */
        }

        ai_scale_grads(m, 1.0f / (float)a->batch);     /* 4. 梯度取平均 */
        float clip = ai_clip_grads(m, GRAD_CLIP);      /* 5. 梯度裁剪（返回本次的缩放系数）*/
        ai_adam_step(m, a->lr);                        /* 6. Adam 更新参数 */

        float avg = batch_loss / (float)a->batch;      /* 本 batch 的平均损失 */
        ema_loss = (step == 1) ? avg : (ema_loss * 0.95f + avg * 0.05f); /* 平滑更新 */

        if (step == 1 || step % a->log_every == 0 || step == a->steps) { /* 按节奏打印日志 */
            float vloss = 0.0f, vacc = 0.0f;           /* 验证损失与准确率 */
            eval_region(m, c, ids + n_train, n_val, &vloss, &vacc); /* 在验证集上抽样评估 */
            double elapsed = ai_now() - t_start;       /* 已耗时 */
            double tps = elapsed > 0.0 ? (double)step * (double)a->batch / elapsed : 0.0; /* 样本/秒 */
            printf("[train] 步 %4d/%d  损失 %.4f  困惑度 %.2f | 验证损失 %.4f 困惑度 %.2f 命中率 %.1f%% | 裁剪系数 %.3f | %.0f 样本/秒\n",
                   step, a->steps, (double)ema_loss, (double)expf(ema_loss), (double)vloss, (double)expf(vloss),
                   (double)vacc * 100.0, (double)clip, tps); /* 一行打印所有关键指标 */
        }
    }

    double t_train = ai_now() - t_start;               /* 训练阶段总耗时 */
    printf("[train] 训练完成：%d 步，用时 %.2f 秒（%.0f 样本/秒）\n",
           a->steps, t_train, t_train > 0.0 ? (double)a->steps * (double)a->batch / t_train : 0.0);

    /* ---- 步骤 6：存盘 ---- */
    if (ai_model_save(m, a->model_path) == 0) {        /* 保存模型（纯文本，含词表和 Adam 状态）*/
        long sz = ai_file_size(a->model_path);         /* 查询文件大小 */
        printf("[train] 模型已保存: %s（纯文本，%ld 字节）\n", a->model_path, sz); /* 报告路径与大小 */
    }

    /* ---- 步骤 7：立刻做一次生成演示（最小可演示的关键一步）---- */
    if (!a->no_demo) {                                 /* 未指定 --no-demo 时演示 */
        const char *demo_prompt = "";                  /* 默认空提示词 */
        size_t hlen = ds.len > (size_t)m->C ? (size_t)m->C : ds.len; /* 取前 C 个字节 */
        char *head = (char *)ai_malloc(hlen + 1);      /* 用训练语料的前 C 个字节当提示词，效果最直观（C 可变，故动态分配）*/
        for (size_t i = 0; i < hlen; ++i) head[i] = ds.buf[i];       /* 逐字节拷贝 */
        head[hlen] = '\0';                             /* 补结尾 */
        if (hlen > 0) demo_prompt = head;              /* 非空则使用 */
        int glen = 200;                                /* 演示生成 200 个字符 */
        char *out = (char *)ai_malloc((size_t)glen + 1); /* 结果缓冲 */
        generate_text(m, demo_prompt, glen, 0.5f, out); /* 温度 0.5：偏保守，更贴近语料风格 */
        printf("\n[train] 示例生成（提示词 = 语料开头，温度 0.5）：\n");
        printf("--------\n%s%s\n--------\n", demo_prompt, out); /* 打印提示词 + 续写内容 */
        free(out);                                     /* 释放结果缓冲 */
        free(head);                                    /* 释放提示词缓冲 */
    }

    free(ctx);                                         /* 释放训练窗口缓冲 */
    ai_cache_free(c);                                  /* 释放缓存 */
    ai_model_free(m);                                  /* 释放模型 */
    free(ids);                                         /* 释放 id 序列 */
    dataset_free(&ds);                                 /* 释放数据集 */
    printf("[train] 总用时 %.2f 秒\n", ai_now() - t0); /* 报告端到端耗时 */
    return 0;                                          /* 成功退出 */
}

/* ----------------------------------------------------------------------------
 * 四、子命令：gen / eval / info
 * ---------------------------------------------------------------------------- */
int gen_run(const AiArgs *a)
{
    Model *m = ai_model_load(a->model_path);           /* 加载模型（含词表映射）*/
    if (m == NULL) return 1;                           /* 加载失败 */
    printf("[gen] 架构：%s，模型：上下文 %d，嵌入 %d，隐层/FFN %d，词表 %d，参数 %zu 个\n",
           ai_arch_name(m->arch), m->C, m->D, m->H, m->V, ai_model_params(m)); /* 打印架构与结构信息 */

    const char *prompt = a->prompt ? a->prompt : "";    /* 未给提示词就用空串 */
    char *from_file = NULL;                             /* 从文件读到的提示词（需要 free） */
    if (a->prompt_file != NULL) {                       /* 指定了 --prompt-file 就以文件为准 */
        from_file = read_prompt_file(a->prompt_file);   /* 读取文件第一行（UTF-8 字节原样保留）*/
        if (from_file == NULL) { ai_model_free(m); return 1; } /* 读文件失败则退出 */
        prompt = from_file;                             /* 覆盖 --prompt（文件优先级更高）*/
        printf("[gen] 提示词来自文件：%s（%zu 字节）\n", a->prompt_file, strlen(prompt));
        if (strlen(prompt) == 0) printf("[gen] 注意：文件第一行为空，等于没有提示词\n"); /* 提醒但不报错 */
    }
    char *out = (char *)ai_malloc((size_t)a->gen_len + 1); /* 结果缓冲 */
    ai_srand((uint64_t)a->seed);                       /* 采样也支持固定种子复现 */
    generate_text(m, prompt, a->gen_len, a->temp, out); /* 自回归生成 */

    printf("[gen] 提示词：%s\n", prompt);              /* 回显提示词 */
    printf("[gen] 温度 %.2f，生成 %d 个字符：\n--------\n%s%s\n--------\n",
           (double)a->temp, a->gen_len, prompt, out);  /* 打印"提示词 + 续写" */

    free(out);                                         /* 释放缓冲 */
    free(from_file);                                   /* 释放从文件读来的提示词（NULL 时 free 无害）*/
    ai_model_free(m);                                  /* 释放模型 */
    return 0;                                          /* 成功退出 */
}

int eval_run(const AiArgs *a)
{
    Model *m = ai_model_load(a->model_path);           /* 加载模型 */
    if (m == NULL) return 1;                           /* 加载失败 */
    Dataset ds;                                        /* 数据集 */
    dataset_init(&ds, a->cap_bytes);                   /* 初始化上限 */
    ds.max_file = a->max_file;                         /* 单文件上限由命令行决定 */
    if (dataset_scan(&ds, a->data_dir) != 0) { ai_model_free(m); return 1; } /* 扫描语料 */
    dataset_report(&ds);                               /* 报告收录情况 */
    if (ds.len <= (size_t)m->C + 1) {                  /* 语料太短无法评估 */
        fprintf(stderr, "[eval] 语料不足，无法评估\n");
        dataset_free(&ds); ai_model_free(m); return 1; /* 清理并退出 */
    }

    int32_t *ids = (int32_t *)ai_malloc(sizeof(int32_t) * ds.len); /* id 序列 */
    for (size_t i = 0; i < ds.len; ++i) ids[i] = ai_model_byte2id(m, ds.buf[i]); /* 用"模型自己的词表"编码 */

    Cache *c = ai_cache_new(m);                         /* 缓存 */
    float loss = 0.0f, acc = 0.0f;                      /* 评估结果 */
    eval_region(m, c, ids, ds.len, &loss, &acc);         /* 在整个语料上抽样评估（含训练部分，会偏乐观）*/
    printf("[eval] 平均损失 %.4f | 困惑度 %.2f | 贪心命中率 %.1f%%\n",
           (double)loss, (double)expf(loss), (double)acc * 100.0); /* 打印三项指标 */

    printf("[eval] 说明：此处语料包含训练时见过的内容，指标会比真实泛化偏乐观；\n");
    printf("       要衡量泛化，请用 --data 指向模型没见过的文本。\n");

    ai_cache_free(c);                                  /* 释放缓存 */
    free(ids);                                         /* 释放 id 序列 */
    dataset_free(&ds);                                 /* 释放数据集 */
    ai_model_free(m);                                  /* 释放模型 */
    return 0;                                          /* 成功退出 */
}

int info_run(const AiArgs *a)
{
    Model *m = ai_model_load(a->model_path);           /* 加载模型 */
    if (m == NULL) return 1;                           /* 加载失败 */
    size_t np = ai_model_params(m);                    /* 参数量 */
    long   fs = ai_file_size(a->model_path);           /* 文件字节数 */
    printf("[info] 模型文件 : %s\n", a->model_path);   /* 文件路径 */
    printf("[info] 文件格式 : %s 第 %d 版（纯文本，%ld 字节，记事本可直接打开）\n",
           AI_FMT_ID, AI_FMT_VER, fs);                 /* 格式说明：文本格式便于人工观察 */
    printf("[info] 架构     : %s\n", ai_arch_name(m->arch)); /* 架构名：mlp 或 transformer */
    if (m->arch == AI_ARCH_TF) {                       /* Transformer 特有的头数信息 */
        printf("[info] 注意力头数 A = %d（每个头分到 %d 维）\n", m->A, m->D / m->A);
    }
    printf("[info] 上下文长度 C = %d（用前 C 个字符预测下一个）\n", m->C); /* 结构参数 */
    printf("[info] 嵌入维度 D = %d\n", m->D);           /* 结构参数 */
    printf("[info] %s H = %d\n", m->arch == AI_ARCH_TF ? "FFN 宽度  " : "隐层宽度  ", m->H); /* MLP 是隐层，Transformer 是 FFN 中间层 */
    printf("[info] 词表大小 V = %d\n", m->V);           /* 结构参数 */
    printf("[info] 参数量   = %zu 个（float32 约 %.1f KB）\n", np, (double)np * 4.0 / 1024.0); /* 参数量 */
    printf("[info] Adam 已更新 %d 步\n", m->t);         /* 训练进度 */
    ai_model_free(m);                                  /* 释放模型 */
    return 0;                                          /* 成功退出 */
}

/* ----------------------------------------------------------------------------
 * 五、梯度校验（gradcheck）：用有限差分给反向传播做体检
 * ----------------------------------------------------------------------------
 * 导数的定义本身就是"自变量动一点点，函数值动多少"：
 *     dL/dw ≈ ( L(w+ε) - L(w-ε) ) / (2ε)          ← 中心差分，截断误差是 ε² 量级
 * 于是可以这样验证手写的反向传播推导对不对：
 *   1) 正常做一次前向 + 反向，把反向算出来的解析梯度留在 par[].g 里；
 *   2) 挑一个权重元素，让它 +ε 算一次总损失，再 -ε 算一次总损失；
 *   3) 用 (L+ - L-)/(2ε) 去比解析梯度，误差足够小就说明这一环推导无误。
 * 这是纯 C 手写反向传播时最值得拥有的"单元测试"：一次运行就能同时盯住
 * 注意力打分/softmax/多头拼接、LayerNorm、残差相加、ReLU、交叉熵所有环节。
 * 代价是每抽查一个元素要额外算 2 次全量前向，所以只抽查少量下标（--checks）。
 * ---------------------------------------------------------------------------- */

/* 在一组固定窗口上算总损失（只前向，不碰参数、不碰梯度）。
 * 单独抽成函数是为了让"反向返回的损失"与"纯前向算的损失"用同一份算式，
 * 两边一致才能说明反向传播里那条"损失回传链"没有漏项。*/
static double gcheck_loss(const Model *m, Cache *c, const int32_t *ids, size_t count, int nwin)
{
    double sum = 0.0;                                  /* 损失累加：用 double 减少累加误差 */
    for (int i = 0; i < nwin; ++i) {                   /* 遍历 nwin 个窗口 */
        size_t start = (size_t)i * (count - (size_t)m->C) / (size_t)nwin; /* 均匀铺开窗口起点 */
        ai_forward(m, c, ids + start);                 /* 前向：把从 start 起的 C 个 id 当上下文 */
        int target = ids[start + (size_t)m->C];        /* 第 C+1 个 token 是正确答案 */
        sum += (double)(-logf(c->probs[target] + LOSS_FLOOR)); /* 累加该窗口的交叉熵 */
    }
    return sum;                                        /* 返回总损失 */
}

int gradcheck_run(const AiArgs *a)
{
    enum { GC_BYTES = 512, GC_WINDOWS = 4 };           /* 假语料字节数、窗口个数（定值 = 结果可复现）*/
    if (a->ctx > GC_BYTES / 2) {                       /* 上下文太长就没有窗口可抽了 */
        fprintf(stderr, "[gradcheck] --ctx 需在 1..%d 之间（内置假语料只有 %d 字节）\n",
                GC_BYTES / 2, GC_BYTES);
        return 1;                                      /* 直接报错退出 */
    }

    /* ---- 第一步：造一段确定性的假语料（不读磁盘，保证任何人跑出来都一样）---- */
    static const char alpha[] = "abcdefghijklmnopqrstuvwxyz .,\n"; /* 只用 30 种字符，词表小、算得快 */
    const int nalpha = (int)strlen(alpha);             /* 字母表长度 */
    uint8_t *buf = (uint8_t *)ai_malloc(GC_BYTES);     /* 假语料缓冲 */
    ai_srand(20240607u);                               /* 固定种子：假语料每次都相同 */
    for (int i = 0; i < GC_BYTES; ++i) {               /* 逐字节随机填 */
        buf[i] = (uint8_t)alpha[(int)(ai_rand01() * (float)nalpha)]; /* 均匀取一个字符 */
    }
    Tokenizer tk;                                      /* 词表（就是上面这 30 个字符）*/
    tok_build(&tk, buf, GC_BYTES, 0);                  /* 统计字节频率建表（不打印词表，免得冲散校验结果）*/
    int32_t *ids = (int32_t *)ai_malloc(sizeof(int32_t) * GC_BYTES); /* id 序列 */
    tok_encode(&tk, buf, GC_BYTES, ids);               /* 编码：字节 -> id */

    /* ---- 第二步：建一个随机初始化的模型与缓存 ---- */
    Model *m = ai_model_new(a->arch, tk.V, a->ctx, a->emb, a->hid, a->heads, &tk); /* 随机初始化 */
    Cache *c = ai_cache_new(m);                        /* 前向/反向缓存 */
    if (m->arch == AI_ARCH_TF) {                       /* ---- Transformer 的一个测量学修正 ---- */
        /* ReLU 在 0 处是个"折点"：随机初始化时大约一半神经元的加权和是负的，被截断成 0。
         * 对这类神经元，解析梯度是 0，而中心差分却会给出 (p+ε)/(2ε) 这种非零值
         * （±ε 两次前向里只有一侧跨过了折点），相对误差能到 100%，并顺着反向传播
         * 污染所有上游张量的校验结果。把 FFN 偏置整体抬高，让全部神经元都落在
         * 线性区（此时 ReLU 就是恒等函数），差分才是有意义的比较。
         * 注意：这只影响校验用的这个临时模型，训练代码与模型文件都不受影响。*/
        for (int i = 0; i < m->H; ++i) m->bf1[i] += 10.0f; /* 抬高偏置：加权和恒为正，不触发截断 */
        printf("[gradcheck] Transformer 的 ReLU 已抬高到线性区（bf1 += 10），避免折点造成假报警\n");
    }
    printf("[gradcheck] 架构 %s，上下文 %d，嵌入 %d，%s %d，词表 %d，参数 %zu 个\n",
           ai_arch_name(m->arch), m->C, m->D, m->arch == AI_ARCH_TF ? "FFN" : "隐层",
           m->H, m->V, ai_model_params(m));            /* 打印本次校验的模型规模 */
    printf("[gradcheck] %d 个窗口做校验，每个抽查下标算 +ε / -ε 两次前向（ε = %.4g）\n",
           GC_WINDOWS, (double)a->eps);

    /* ---- 第三步：先拿到"解析梯度"（反向传播算出来的）---- */
    ai_zero_grads(m);                                  /* 梯度先清零，避免上一次的残留 */
    double loss_bw = 0.0;                              /* 反向传播一路累计返回的损失 */
    for (int i = 0; i < GC_WINDOWS; ++i) {             /* 用与 gcheck_loss 完全相同的窗口 */
        size_t start = (size_t)i * ((size_t)GC_BYTES - (size_t)m->C) / (size_t)GC_WINDOWS;
        ai_forward(m, c, ids + start);                 /* 前向 */
        loss_bw += (double)ai_backward(m, c, ids[start + (size_t)m->C]); /* 反向：累积梯度 */
    }
    double loss_fw = gcheck_loss(m, c, ids, GC_BYTES, GC_WINDOWS); /* 纯前向算同一个损失 */
    printf("[gradcheck] 总损失：反向报 %.6f，纯前向算 %.6f（两者之差 %.2e，应远小于 1e-5）\n",
           loss_bw, loss_fw, fabs(loss_bw - loss_fw));

    /* ---- 第四步：逐张量抽查下标，比较数值梯度与解析梯度 ---- */
    const double eps = (double)a->eps;                 /* 有限差分步长 */
    int total = 0, bad_total = 0, bad_param = 0;       /* 抽查总数、超差数、有问题的张量数 */
    for (int p = 0; p < m->nparam; ++p) {              /* 遍历每一个张量 */
        Param *P = &m->par[p];                         /* 当前张量 */
        size_t stride = P->n / (size_t)a->checks;      /* 抽查步长：均匀铺满整个张量 */
        if (stride < 1) stride = 1;                    /* 张量比抽查数还小就逐个查 */
        float worst = 0.0f;                             /* 本张量的最大相对误差 */
        double worst_abs = 0.0, worst_ratio = 0.0;      /* 最大绝对差、以及"用掉多少容差" */
        double wnum = 0.0, wana = 0.0, wtol = 0.0;      /* 最差那个元素的两侧数值与容差 */
        size_t wk = 0;                                 /* 最差元素的下标 */
        int checked = 0, bad = 0;                      /* 已抽查个数、超差个数 */
        for (size_t k = 0; k < P->n && checked < a->checks; k += stride, ++checked) {
            float w0 = P->w[k];                        /* 记住原值：最后必须还原 */
            P->w[k] = w0 + (float)eps;                 /* 右扰动 */
            double lp = gcheck_loss(m, c, ids, GC_BYTES, GC_WINDOWS); /* L(w+ε) */
            P->w[k] = w0 - (float)eps;                 /* 左扰动 */
            double lm = gcheck_loss(m, c, ids, GC_BYTES, GC_WINDOWS); /* L(w-ε) */
            P->w[k] = w0;                              /* 还原原值，否则后面全部错乱 */
            double num = (lp - lm) / (2.0 * eps);      /* 数值梯度（中心差分）*/
            double ana = (double)P->g[k];              /* 解析梯度（反向传播给的）*/
            double scale = fabs(num) > fabs(ana) ? fabs(num) : fabs(ana); /* 两者中较大者 */
            double rel = fabs(num - ana) / (scale > 1e-8 ? scale : 1e-8); /* 相对误差 */
            double tol = 1e-4 + 1e-2 * scale;          /* 容差：绝对 1e-4 再加 1% 相对 */
            double diff = fabs(num - ana);             /* 差值 */
            if (rel > (double)worst) worst = (float)rel; /* 记录本张量最坏情况 */
            if (diff > worst_abs) worst_abs = diff;    /* 记录最大绝对差 */
            if (diff / tol > worst_ratio) {             /* 记录"最接近失败"的程度 */
                worst_ratio = diff / tol;              /* 比值越大越说明有问题 */
                wnum = num; wana = ana; wtol = tol; wk = k; /* 连它的具体数值一起记下，便于定位 */
            }
            if (diff > tol) ++bad;                     /* 超出容差记为不一致 */
        }
        total += checked;                              /* 累计抽查个数 */
        bad_total += bad;                              /* 累计超差个数 */
        if (bad) ++bad_param;                          /* 这个张量有问题 */
        printf("[gradcheck] %-6s 元素 %6zu  抽查 %3d  最大差 %.2e  相对 %.2e  用掉容差 %8.2e  %s\n",
               P->name, P->n, checked, worst_abs, (double)worst, worst_ratio,
               bad ? "不一致 <<<" : "OK");
        if (bad)                                       /* 有超差时补一行"最差那个元素"的细节 */
            printf("[gradcheck]   ↳ 最差下标 %-6zu 数值 %.6e  解析 %.6e  差 %.2e  容差 %.2e  （超差 %d/%d 个）\n",
                   wk, wnum, wana, fabs(wnum - wana), wtol, bad, checked);
    }

    int rc = (bad_total == 0) ? 0 : 1;                 /* 全过才返回 0 */
    printf("[gradcheck] 结论：抽查 %d 个下标，%d 个不一致，%d/%d 个张量有问题 -> %s\n",
           total, bad_total, bad_param, m->nparam, rc == 0 ? "梯度正确" : "梯度有问题！");

    ai_cache_free(c);                                  /* 释放缓存 */
    ai_model_free(m);                                  /* 释放模型 */
    free(ids);                                         /* 释放 id 序列 */
    free(buf);                                         /* 释放假语料 */
    return rc;                                         /* 返回退出码：0 = 通过，1 = 有问题 */
}

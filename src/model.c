/* ============================================================================
 * model.c —— 模型层：参数清单、两种架构的前向分发、优化器、存盘与加载
 * ----------------------------------------------------------------------------
 * 本文件支持两种架构，靠 Model.arch 切换（前向/反向在函数开头一行分派）：
 *
 *   AI_ARCH_MLP（model.c 自己实现）
 *     输入: 前 C 个字符的 id 序列  [t-C, ..., t-1]
 *        |  嵌入查表 + 首尾拼接
 *     x  : C*D 维向量
 *        |  全连接 + tanh
 *     h  : H 维隐层激活
 *        |  全连接（输出层）-> logits -> softmax
 *     probs : 下一个字符的概率分布
 *
 *   AI_ARCH_TF（实现在 tf.c，本文件只负责把参数登记好、把调用转过去）
 *     词嵌入 + 位置嵌入 -> 多头因果自注意力 -> 残差 -> LN -> FFN -> 残差 -> LN
 *        -> 只取最后一个位置 -> logits -> softmax
 *
 * 训练目标两种架构完全一样：最小化交叉熵 loss = -log(probs[target])。
 * 训练方式也一样：反向传播求梯度，Adam 更新参数——所以优化器代码可以共用。
 * ============================================================================ */
#include "ai.h"                    /* 公共声明 */

/* ----------------------------------------------------------------------------
 * 一、参数登记：一个模型由若干个「可训练张量」组成
 * ----------------------------------------------------------------------------
 * 每个张量需要四块同样大小的内存：参数 w、梯度 g、Adam 一阶矩 m、Adam 二阶矩 v。
 * 这里用 register_param() 一次性申请四块并登记进 m->par[]，返回登记项的指针；
 * 调用方把它赋给 m->Wq 之类的"别名"，前向/反向里就能写 m->Wq[i] 了。
 * 好处：申请与释放都只在一个地方，形状定义也只写一次（rows × cols）。
 * ---------------------------------------------------------------------------- */

/* 申请一块 n 个 float 的零初始化内存（n=0 时也返回合法指针，省去调用方判空）*/
static float *alloc_floats(size_t n)
{
    return (float *)ai_calloc(n ? n : 1, sizeof(float)); /* calloc：全 0；梯度/Adam 状态本来就要从 0 开始 */
}

/* 登记一个张量：分配 w/g/m/v 四块内存，填好形状与名字，返回清单项的指针。*/
static Param *register_param(Model *m, const char *name, int rows, int cols)
{
    if (m->nparam >= MAX_PARAMS) {                     /* 清单满了（理论上不会，MAX_PARAMS 留了足够余量）*/
        fprintf(stderr, "[model] 参数张量超过上限 %d 个\n", MAX_PARAMS);
        exit(1);                                       /* 这是编程错误，直接终止比带着半个模型跑下去安全 */
    }
    Param *p = &m->par[m->nparam++];                   /* 取下一个空位并让计数加一 */
    p->name = name;                                    /* 段名：存盘/加载与报错时用 */
    p->rows = rows;                                    /* 行数 */
    p->cols = cols;                                    /* 列数 */
    p->n    = (size_t)rows * (size_t)cols;             /* 元素总数 */
    p->w = alloc_floats(p->n);                         /* 参数本体，先全 0（偏置/LayerNorm 参数正好要 0，权重稍后覆盖）*/
    p->g = alloc_floats(p->n);                         /* 梯度，必须从 0 开始累积 */
    p->m = alloc_floats(p->n);                         /* Adam 一阶矩 */
    p->v = alloc_floats(p->n);                         /* Adam 二阶矩 */
    return p;                                          /* 返回清单项，调用方可用它初始化参数值 */
}


/* 均匀分布初始化：把 n 个权重初始化到 [-scale, scale]。
 * 神经网络绝不能全部初始化为 0：那样同一层的神经元完全对称，永远学出同样的特征。*/
static void init_uniform(float *w, size_t n, float scale)
{
    for (size_t i = 0; i < n; ++i) {                   /* 逐个元素 */
        w[i] = (ai_rand01() * 2.0f - 1.0f) * scale;    /* rand01 得到 [0,1)，映射到 [-scale, scale] */
    }
}

/* 按架构登记全部参数张量，并把 m->Wq 之类的别名指针接好。
 * 这个函数是"模型长什么样"的唯一权威描述：
 * 参数量统计、存盘顺序、加载分配、优化器遍历全部从 m->par[] 派生，
 * 因此不会再出现"某个数组忘了清零/忘了存/忘了更新"这类 bug。*/
static void build_params(Model *m)
{
    const int C = m->C, D = m->D, H = m->H, V = m->V;  /* 各维度（TF 的 H 是 FFN 宽度）*/
    m->nparam = 0;                                     /* 从空清单开始 */

    /* 嵌入表两种架构都有：把每个 token 的 id 映射成一个 D 维向量 */
    m->E  = register_param(m, "E", V, D)->w;           /* 查表得到向量，是模型唯一"认识字"的地方 */

    if (m->arch == AI_ARCH_TF) {                       /* ---------- Transformer 的参数 ---------- */
        m->P    = register_param(m, "P", C, D)->w;         /* 位置嵌入：C 个位置各一个 D 维向量，让模型知道"先后" */
        m->Wq   = register_param(m, "Wq", D, D)->w;        /* 查询投影 Q = a·Wq：问"我在找什么信息" */
        m->bq   = register_param(m, "bq", 1, D)->w;        /* Q 的偏置 */
        m->Wk   = register_param(m, "Wk", D, D)->w;        /* 键投影 K = a·Wk：答"我是什么信息" */
        m->bk   = register_param(m, "bk", 1, D)->w;        /* K 的偏置 */
        m->Wv   = register_param(m, "Wv", D, D)->w;        /* 值投影 V = a·Wv：答"我能提供什么内容" */
        m->bv   = register_param(m, "bv", 1, D)->w;        /* V 的偏置 */
        m->Wo   = register_param(m, "Wo", D, D)->w;        /* 多头结果拼接后再做一次线性混合 */
        m->bo   = register_param(m, "bo", 1, D)->w;        /* 混合的偏置 */
        m->lng1 = register_param(m, "lng1", 1, D)->w;      /* 注意力前的 LayerNorm 缩放 γ（初始 1）*/
        m->lnb1 = register_param(m, "lnb1", 1, D)->w;      /* 注意力前的 LayerNorm 平移 β（初始 0）*/
        m->lng2 = register_param(m, "lng2", 1, D)->w;      /* FFN 前的 LayerNorm */
        m->lnb2 = register_param(m, "lnb2", 1, D)->w;
        m->lngf = register_param(m, "lngf", 1, D)->w;      /* 末端 LayerNorm（投影到词表前）*/
        m->lnbf = register_param(m, "lnbf", 1, D)->w;
        m->Wf1  = register_param(m, "Wf1", H, D)->w;       /* FFN 第一层：D -> H，逐位置独立处理 */
        m->bf1  = register_param(m, "bf1", 1, H)->w;
        m->Wf2  = register_param(m, "Wf2", D, H)->w;       /* FFN 第二层：H -> D，回到残差可相加的维度 */
        m->bf2  = register_param(m, "bf2", 1, D)->w;
        m->Wout = register_param(m, "Wout", V, D)->w;      /* 输出投影：把最后位置的向量变成词表打分 */
        m->bout = register_param(m, "bout", 1, V)->w;
    } else {                                           /* ---------- 原 MLP 的参数 ---------- */
        const size_t K = (size_t)C * (size_t)D;        /* 输入向量长度 */
        m->W1 = register_param(m, "W1", H, (int)(K > 0 ? K : 1))->w; /* 隐层权重 H×(C*D) */
        m->b1 = register_param(m, "b1", 1, H)->w;      /* 隐层偏置 */
        m->W2 = register_param(m, "W2", V, H)->w;      /* 输出层权重 V×H */
        m->b2 = register_param(m, "b2", 1, V)->w;      /* 输出层偏置 */
    }
    m->t = 0;                                          /* Adam 步数从 0 开始 */
}

/* 申请一个模型的全部参数（含梯度与 Adam 状态），但不随机初始化参数值。
 * 训练时段用它 + 随机初始化；加载时段用它 + 从文件读入。*/
static Model *model_alloc(int arch, int V, int C, int D, int H, int heads, const Tokenizer *tk)
{
    Model *m = (Model *)ai_calloc(1, sizeof(Model));   /* 结构体清零：所有指针先为 NULL */
    m->arch = arch;                                    /* 记录架构，前向/反向据此分派 */
    m->V = V;                                          /* 记录词表大小 */
    m->C = C;                                          /* 记录上下文长度 */
    m->D = D;                                          /* 记录嵌入维度 */
    m->H = H;                                          /* MLP：隐层宽度；Transformer：FFN 宽度 */
    m->A = (arch == AI_ARCH_TF) ? heads : 1;           /* 注意力头数（MLP 用不到，置 1 保持数值合法）*/
    if (m->A < 1) m->A = 1;                            /* 防御：头数至少 1 */
    if (m->arch == AI_ARCH_TF && D % m->A != 0) {       /* 多头要求 D 能被头数整除，否则切分不出等长的头 */
        fprintf(stderr, "[model] D=%d 无法被 heads=%d 整除\n", D, m->A);
        exit(1);                                       /* 参数不合法，直接终止并提示 */
    }
    for (int i = 0; i < 256; ++i) m->b2id[i] = -1;     /* 词表映射先置为"未知" */
    if (tk != NULL) {                                  /* 若给了分词器，就把词表复制进模型（便于随模型存盘） */
        m->V = tk->V;                                  /* 以分词器的词表大小为准（覆盖入参）*/
        memcpy(m->b2id, tk->b2id, sizeof(m->b2id));    /* 复制 字节->id 表 */
        memcpy(m->id2b, tk->id2b, sizeof(m->id2b));    /* 复制 id->字节 表 */
    }
    build_params(m);                                   /* 按架构申请参数并登记清单 */
    return m;                                          /* 返回构建好的模型（参数值仍是 0）*/
}

/* 按架构随机初始化参数：让"每个神经元一开始看到的数据都略有不同"。*/
static void init_params(Model *m)
{
    const int D = m->D, H = m->H;                      /* 常用维度 */
    const int K = m->C * m->D;                         /* MLP 输入向量长度 */

    if (m->arch == AI_ARCH_TF) {                       /* ---------- Transformer ---------- */
        init_uniform(m->E,    (size_t)m->V * D, 1.0f / sqrtf((float)D)); /* 嵌入：扇入 D */
        init_uniform(m->P,    (size_t)m->C * D, 0.02f);                  /* 位置嵌入：用小常数即可 */
        init_uniform(m->Wq,   (size_t)D * D,    1.0f / sqrtf((float)D)); /* 四个投影矩阵扇入都是 D */
        init_uniform(m->Wk,   (size_t)D * D,    1.0f / sqrtf((float)D));
        init_uniform(m->Wv,   (size_t)D * D,    1.0f / sqrtf((float)D));
        init_uniform(m->Wo,   (size_t)D * D,    1.0f / sqrtf((float)D));
        init_uniform(m->Wf1,  (size_t)H * D,    1.0f / sqrtf((float)D)); /* FFN 第一层扇入 D */
        init_uniform(m->Wf2,  (size_t)D * H,    1.0f / sqrtf((float)H)); /* FFN 第二层扇入 H */
        init_uniform(m->Wout, (size_t)m->V * D, 1.0f / sqrtf((float)D)); /* 输出投影扇入 D */
        for (int i = 0; i < D; ++i) {                  /* LayerNorm 的 γ 必须是 1：否则一开始就把信号缩放坏了 */
            m->lng1[i] = 1.0f; m->lng2[i] = 1.0f; m->lngf[i] = 1.0f;
        }
    } else {                                           /* ---------- MLP ---------- */
        /* 初始化尺度取 1/sqrt(扇入)，让每层输出的方差大致稳定（经典 Xavier 的简化写法）*/
        init_uniform(m->E,  (size_t)m->V * D, 1.0f / sqrtf((float)D));  /* 嵌入：扇入是 D */
        init_uniform(m->W1, (size_t)H * K,    1.0f / sqrtf((float)K));  /* 隐层：扇入是 C*D */
        init_uniform(m->W2, (size_t)m->V * H, 1.0f / sqrtf((float)H));  /* 输出层：扇入是 H */
    }
}

/* 对外接口：新建模型并随机初始化参数。*/
Model *ai_model_new(int arch, int V, int C, int D, int H, int heads, const Tokenizer *tk)
{
    Model *m = model_alloc(arch, V, C, D, H, heads, tk); /* 先申请全部参数 */
    init_params(m);                                      /* 再随机初始化 */
    return m;                                            /* 返回可训练模型 */
}

/* 释放模型所有参数与结构体本身。*/
void ai_model_free(Model *m)
{
    if (m == NULL) return;                             /* 空指针直接返回，方便调用方无脑调用 */
    for (int i = 0; i < m->nparam; ++i) {              /* 遍历参数清单：每个张量四块内存 */
        free(m->par[i].w); free(m->par[i].g);          /* 参数与梯度 */
        free(m->par[i].m); free(m->par[i].v);          /* Adam 一阶矩与二阶矩 */
    }
    free(m);                                           /* 结构体本身 */
}

/* 统计可训练参数总量：用来直观感受"模型有多大"。*/
size_t ai_model_params(const Model *m)
{
    size_t n = 0;                                      /* 累加器 */
    for (int i = 0; i < m->nparam; ++i) n += m->par[i].n; /* 把每个张量的元素数加起来 */
    return n;                                          /* MLP 与 TF 都能正确统计 */
}

/* 架构编号 -> 可读名字：日志、模型文件、错误提示里都用这个名字。*/
const char *ai_arch_name(int arch)
{
    return (arch == AI_ARCH_TF) ? ARCH_TF_NAME : ARCH_MLP_NAME; /* 未知编号一律当 MLP 处理 */
}

/* 架构名字 -> 编号：只认 "mlp" 与 "transformer"（大小写不敏感），其它返回 -1。*/
int ai_arch_parse(const char *s)
{
    char buf[32];                                      /* 小写化后的名字（命令行输入可能带大写）*/
    int i = 0;                                         /* 写指针 */
    for (; s != NULL && s[i] != '\0' && i < (int)sizeof(buf) - 1; ++i) { /* 逐字符复制 */
        char ch = s[i];                                /* 当前字符 */
        buf[i] = (ch >= 'A' && ch <= 'Z') ? (char)(ch - 'A' + 'a') : ch; /* 大写转小写 */
    }
    buf[i] = '\0';                                     /* 收尾 */
    if (strcmp(buf, ARCH_MLP_NAME) == 0) return AI_ARCH_MLP; /* "mlp" */
    if (strcmp(buf, ARCH_TF_NAME) == 0) return AI_ARCH_TF;   /* "transformer" */
    return -1;                                         /* 不认识 */
}

/* ----------------------------------------------------------------------------
 * 二、缓存：前向的中间结果，反向要用
 * ---------------------------------------------------------------------------- */
Cache *ai_cache_new(const Model *m)
{
    Cache *c = (Cache *)ai_calloc(1, sizeof(Cache));   /* 结构体清零 */
    const size_t C = (size_t)m->C, D = (size_t)m->D, V = (size_t)m->V; /* 常用尺寸 */
    c->ctx    = (int32_t *)ai_malloc(sizeof(int32_t) * C);            /* 上下文 token id */
    c->logits = (float *)ai_malloc(sizeof(float) * V);                /* 输出打分 */
    c->probs  = (float *)ai_malloc(sizeof(float) * V);                /* 概率 */
    c->dlogits = (float *)ai_malloc(sizeof(float) * V);               /* 反向：dL/dlogits，两种架构共用 */

    if (m->arch == AI_ARCH_TF) {                       /* ---------- Transformer 专用缓冲 ---------- */
        const size_t H = (size_t)m->H, A = (size_t)m->A; /* FFN 宽度、头数 */
        c->xe    = (float *)ai_malloc(sizeof(float) * C * D);   /* 嵌入 + 位置，残差的起点 */
        c->a1    = (float *)ai_malloc(sizeof(float) * C * D);   /* LN1 之后的归一化输入 */
        c->q     = (float *)ai_malloc(sizeof(float) * C * D);   /* 查询 */
        c->kk    = (float *)ai_malloc(sizeof(float) * C * D);   /* 键 */
        c->vv    = (float *)ai_malloc(sizeof(float) * C * D);   /* 值 */
        c->attn  = (float *)ai_malloc(sizeof(float) * A * C * C); /* 每个头的注意力权重（因果掩码后）*/
        c->ao    = (float *)ai_malloc(sizeof(float) * C * D);   /* 每个头加权求和后的输出（拼接前）*/
        c->o     = (float *)ai_malloc(sizeof(float) * C * D);   /* 多头拼接 + Wo 投影之后 */
        c->x1    = (float *)ai_malloc(sizeof(float) * C * D);   /* 第一个残差相加的结果 */
        c->a2    = (float *)ai_malloc(sizeof(float) * C * D);   /* LN2 之后（FFN 的输入）*/
        c->ff    = (float *)ai_malloc(sizeof(float) * C * H);   /* FFN 隐层激活 */
        c->fo    = (float *)ai_malloc(sizeof(float) * C * D);   /* FFN 输出 */
        c->x2    = (float *)ai_malloc(sizeof(float) * C * D);   /* 第二个残差相加的结果 */
        c->hf    = (float *)ai_malloc(sizeof(float) * D);       /* 末端 LN 之后、最后位置的向量 */
        c->lnst  = (float *)ai_malloc(sizeof(float) * 6 * C);   /* 三处 LayerNorm 的均值/逆标准差（每位置各 1 个）*/
        c->dao   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dao */
        c->dattn = (float *)ai_malloc(sizeof(float) * A * C * C); /* 反向：dL/dattn */
        c->dq    = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dq */
        c->dk    = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dk */
        c->dv    = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dv */
        c->da1   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/da1 */
        c->dx1   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dx1 */
        c->dx2   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dx2 */
        c->dhf   = (float *)ai_malloc(sizeof(float) * D);       /* 反向：dL/dhf */
        c->dff   = (float *)ai_malloc(sizeof(float) * C * H);   /* 反向：dL/dff */
        c->da2   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/da2 */
        c->dxe   = (float *)ai_malloc(sizeof(float) * C * D);   /* 反向：dL/dxe（一路到嵌入与位置）*/
    } else {                                           /* ---------- MLP 专用缓冲 ---------- */
        c->x       = (float *)ai_malloc(sizeof(float) * C * D); /* 输入向量 */
        c->h       = (float *)ai_malloc(sizeof(float) * (size_t)m->H); /* 隐层激活 */
        c->dh      = (float *)ai_malloc(sizeof(float) * (size_t)m->H); /* 反向：dL/dh */
        c->dpre    = (float *)ai_malloc(sizeof(float) * (size_t)m->H); /* 反向：tanh 前的梯度 */
        c->dx      = (float *)ai_malloc(sizeof(float) * C * D); /* 反向：dL/dx */
    }
    return c;                                          /* 返回缓存 */
}

void ai_cache_free(Cache *c)
{
    if (c == NULL) return;                             /* 空指针保护 */
    free(c->ctx);                                      /* 上下文 id 数组 */
    free(c->logits); free(c->probs); free(c->dlogits); /* 两种架构共用 */
    /* MLP 专用 */
    free(c->x); free(c->h); free(c->dh); free(c->dpre); free(c->dx);
    /* Transformer 专用（没申请到的就是 NULL，free(NULL) 是合法的）*/
    free(c->xe); free(c->a1); free(c->q); free(c->kk); free(c->vv); free(c->attn);
    free(c->ao); free(c->o); free(c->x1); free(c->a2); free(c->ff); free(c->fo);
    free(c->x2); free(c->hf); free(c->lnst);
    free(c->dao); free(c->dattn); free(c->dq); free(c->dk); free(c->dv);
    free(c->da1); free(c->dx1); free(c->dx2); free(c->dhf); free(c->dff); free(c->da2); free(c->dxe);
    free(c);                                           /* 结构体本身 */
}

/* ----------------------------------------------------------------------------
 * 三、前向传播：ids -> 概率分布
 * ---------------------------------------------------------------------------- */

/* 数值稳定的 softmax：先减最大值再取指数。
 * 减去最大值不改变数学结果（分子分母同乘一个常数），但能避免 expf 溢出成 inf。*/
void ai_softmax(const float *z, float *p, int n)      /* 非 static：tf.c 里的输出层也要用它，避免重复实现 */
{
    float mx = z[0];                                   /* 先假设第 0 个最大 */
    for (int i = 1; i < n; ++i) if (z[i] > mx) mx = z[i]; /* 扫描一遍找出真实最大值 */
    float sum = 0.0f;                                  /* 指数和，用于归一化 */
    for (int i = 0; i < n; ++i) {                      /* 逐个计算指数 */
        p[i] = expf(z[i] - mx);                        /* e^(z_i - max)，数值范围安全 */
        sum += p[i];                                   /* 累加 */
    }
    for (int i = 0; i < n; ++i) p[i] /= sum;           /* 除以总和，得到概率分布（和为 1） */
}

/* MLP 前向：把 ctx 里的 C 个 token 变成下一个 token 的概率分布，写进缓存 c。*/
static void mlp_forward(const Model *m, Cache *c, const int32_t *ctx)
{
    const int C = m->C, D = m->D, H = m->H, V = m->V;  /* 取出维度，后面写起来短一些 */
    const size_t K = (size_t)C * (size_t)D;            /* 输入向量长度 */

    for (int i = 0; i < C; ++i) c->ctx[i] = ctx[i];    /* 把上下文 id 记进缓存：反向传播要把梯度写回嵌入表 */

    for (int i = 0; i < C; ++i) {                      /* 逐个 token 做"查表"（embedding lookup）*/
        const float *src = m->E + (size_t)ctx[i] * (size_t)D; /* 第 ctx[i] 个 token 的嵌入向量首地址 */
        memcpy(c->x + (size_t)i * (size_t)D, src, sizeof(float) * (size_t)D); /* 拷到输入向量对应片段 */
    }

    for (int j = 0; j < H; ++j) {                      /* 遍历隐层每个神经元 */
        const float *w = m->W1 + (size_t)j * K;        /* W1 第 j 行：该神经元的全部权重 */
        float s = m->b1[j];                            /* 累加器先放偏置 */
        for (size_t k = 0; k < K; ++k) s += w[k] * c->x[k]; /* 加权求和（内积） */
        c->h[j] = tanhf(s);                            /* 非线性激活：tanh 把结果压到 (-1,1) */
    }

    for (int v = 0; v < V; ++v) {                      /* 遍历词表中每个 token，给它打分 */
        const float *w = m->W2 + (size_t)v * (size_t)H; /* W2 第 v 行：该 token 的输出权重 */
        float s = m->b2[v];                            /* 累加器先放偏置 */
        for (int j = 0; j < H; ++j) s += w[j] * c->h[j]; /* 隐层到输出层的加权求和 */
        c->logits[v] = s;                              /* 记录打分（采样时还要用） */
    }

    ai_softmax(c->logits, c->probs, V);                /* 打分 -> 概率分布 */
}

/* 前向总入口：按架构把请求转给对应实现。
 * 对调用方（训练/生成/评估）来说只有这一个函数，换架构不用改任何调用代码。*/
void ai_forward(const Model *m, Cache *c, const int32_t *ctx)
{
    if (m->arch == AI_ARCH_TF) tf_forward(m, c, ctx);  /* 单块 Transformer（实现在 tf.c）*/
    else                       mlp_forward(m, c, ctx); /* 默认走原来的 MLP 路径 */
}

/* ----------------------------------------------------------------------------
 * 四、反向传播：算出 loss，并把所有参数的梯度累加到 g* 数组上
 * ----------------------------------------------------------------------------
 * 关键推导（链式法则，loss = -log p[target]）：
 *   1) dL/dlogits[v] = probs[v] - (v == target ? 1 : 0)      <- softmax+crossentropy 的经典结果
 *   2) dL/dW2[v][j]  = dlogits[v] * h[j] ;  dL/db2[v] = dlogits[v]
 *   3) dL/dh[j]      = Σ_v W2[v][j] * dlogits[v]
 *   4) dL/dpre[j]    = dL/dh[j] * (1 - h[j]^2)               <- tanh 的导数
 *   5) dL/dW1[j][k]  = dpre[j] * x[k] ;  dL/db1[j] = dpre[j]
 *   6) dL/dx[k]      = Σ_j W1[j][k] * dpre[j]                 <- 回传到输入向量
 *   7) dL/dE[token_i] += dL/dx[i*D .. i*D+D-1]                <- 嵌入层"查表"的梯度是散点累加
 * 注意：这里只"累积"，不清零、不更新；清零与更新由 train.c 按 batch 节奏调用。
 * ---------------------------------------------------------------------------- */
/* MLP 反向传播：算出 loss，并把所有参数的梯度累加到梯度数组上。*/
static float mlp_backward(Model *m, Cache *c, int target)   /* 参数与 ai.h 中的原型保持一致 */
{
    const int C = m->C, D = m->D, H = m->H, V = m->V;  /* 维度 */
    const size_t K = (size_t)C * (size_t)D;            /* 输入向量长度 */
    /* 参数清单的固定顺序（由 build_params 保证）：0=E 1=W1 2=b1 3=W2 4=b2 */
    float *gE = m->par[0].g, *gW1 = m->par[1].g, *gb1 = m->par[2].g; /* 前三块的梯度 */
    float *gW2 = m->par[3].g, *gb2 = m->par[4].g;                    /* 后两块的梯度 */

    float loss = -logf(c->probs[target] + LOSS_FLOOR); /* 交叉熵损失：目标字符概率越低，损失越大 */

    for (int v = 0; v < V; ++v) {                      /* 第 1、2 步：输出层梯度 */
        float d = c->probs[v] - (v == target ? 1.0f : 0.0f); /* 预测概率减去 one-hot 真值 */
        c->dlogits[v] = d;                             /* 存下来，下一步算 dh 要用 */
        gb2[v] += d;                                   /* 偏置梯度直接累积 */
        float *gw = gW2 + (size_t)v * (size_t)H;       /* W2 第 v 行的梯度首地址 */
        for (int j = 0; j < H; ++j) gw[j] += d * c->h[j]; /* dW2[v][j] += dlogits[v] * h[j] */
    }

    for (int j = 0; j < H; ++j) {                      /* 第 3 步：梯度回传到隐层激活 */
        float s = 0.0f;                                /* 累加器 */
        for (int v = 0; v < V; ++v) s += m->W2[(size_t)v * (size_t)H + (size_t)j] * c->dlogits[v]; /* Σ_v W2[v][j]*dlogits[v] */
        c->dh[j] = s;                                  /* 记录 dL/dh[j] */
    }

    for (int j = 0; j < H; ++j) {                      /* 第 4 步：穿过 tanh 激活 */
        c->dpre[j] = c->dh[j] * (1.0f - c->h[j] * c->h[j]); /* tanh'(s) = 1 - tanh(s)^2 */
        gb1[j] += c->dpre[j];                          /* 隐层偏置梯度累积 */
    }

    memset(c->dx, 0, sizeof(float) * K);               /* 输入梯度必须从 0 开始累加（缓存会被反复复用，上一轮的值会污染结果）*/

    for (int j = 0; j < H; ++j) {                      /* 第 5、6 步：隐层权重梯度与输入梯度 */
        float dp = c->dpre[j];                         /* 该神经元的"加权和梯度" */
        float *gw = gW1 + (size_t)j * K;               /* W1 第 j 行的梯度首地址 */
        for (size_t k = 0; k < K; ++k) {               /* 遍历输入向量的每个分量 */
            gw[k] += dp * c->x[k];                     /* dW1[j][k] += dpre[j] * x[k] */
            c->dx[k] += m->W1[(size_t)j * K + k] * dp; /* dx[k] += W1[j][k] * dpre[j]（多条 j 累积）*/
        }
    }

    for (int i = 0; i < C; ++i) {                      /* 第 7 步：把输入梯度散点写回嵌入表 */
        int id = c->ctx[i];                            /* 取出第 i 个 token 的 id */
        if (id < 0) id = 0;                            /* 越界保护：过小夹到 0 */
        if (id >= V) id = V - 1;                       /* 越界保护：过大夹到 V-1 */
        float *ge = gE + (size_t)id * (size_t)D;       /* 该 token 嵌入向量的梯度首地址 */
        const float *dxs = c->dx + (size_t)i * (size_t)D; /* 输入向量中该片段的首地址 */
        for (int d = 0; d < D; ++d) ge[d] += dxs[d];   /* 梯度累加：同一个 token 出现多次时会叠加 */
    }

    return loss;                                       /* 返回本样本的损失，训练循环负责取平均 */
}

/* 反向总入口：按架构分派，并返回本样本的交叉熵损失。*/
float ai_backward(Model *m, Cache *c, int target)
{
    if (m->arch == AI_ARCH_TF) return tf_backward(m, c, target); /* 单块 Transformer 的反向（tf.c）*/
    return mlp_backward(m, c, target);                           /* 默认走原来的 MLP 路径 */
}

/* ----------------------------------------------------------------------------
 * 五、优化器：梯度清零 / 缩放 / 裁剪 / Adam 更新
 * ----------------------------------------------------------------------------
 * 这四件事的实现方式完全一样：遍历参数清单 m->par[]，对每一项做同样的操作。
 * 所以「新增一个张量（比如多一个投影矩阵）」不需要在这里改任何一行代码——
 * 这也是当初引入 Param 清单的主要目的（历史上漏改数组踩过坑）。
 * ---------------------------------------------------------------------------- */

void ai_zero_grads(Model *m)
{
    for (int i = 0; i < m->nparam; ++i) {              /* 遍历每个张量 */
        memset(m->par[i].g, 0, sizeof(float) * m->par[i].n); /* 把它的梯度整块清零 */
    }
}

/* 所有梯度乘以同一个系数：用于把一个 batch 内累积的梯度变成"平均值"。*/
void ai_scale_grads(Model *m, float s)
{
    for (int i = 0; i < m->nparam; ++i) {              /* 遍历每个张量 */
        Param *p = &m->par[i];                         /* 当前张量 */
        for (size_t k = 0; k < p->n; ++k) p->g[k] *= s; /* 逐个梯度元素乘上系数 */
    }
}

/* 梯度全局范数裁剪：若整体范数超过 max_norm，就等比缩小所有梯度。
 * 作用是防止个别"离谱样本"把参数一次性推飞（梯度爆炸）。返回实际使用的缩放系数。*/
float ai_clip_grads(Model *m, float max_norm)
{
    double ss = 0.0;                                   /* 梯度平方和（用 double 累加，避免 float 溢出）*/
    for (int i = 0; i < m->nparam; ++i) {              /* 遍历每个张量 */
        const Param *p = &m->par[i];                   /* 当前张量 */
        for (size_t k = 0; k < p->n; ++k) ss += (double)p->g[k] * (double)p->g[k]; /* 累加每个梯度的平方 */
    }
    float norm = (float)sqrt(ss);                      /* 全局范数 = 平方和开方 */
    if (norm <= max_norm || norm <= 0.0f) return 1.0f; /* 没超阈值（或梯度全 0），不缩放 */
    float s = max_norm / norm;                         /* 需要乘的缩放系数 */
    ai_scale_grads(m, s);                              /* 用现成的缩放函数统一处理 */
    return s;                                          /* 返回系数，日志里可以发现"梯度被剪了" */
}

/* Adam 的核心递推（对单个数组生效）：
 *   m = b1*m + (1-b1)*g                     一阶矩：梯度的滑动平均
 *   v = b2*v + (1-b2)*g^2                   二阶矩：梯度平方的滑动平均
 *   m_hat = m / (1 - b1^t), v_hat = v / (1 - b2^t)   偏差校正（早期估计偏小）
 *   w = w - lr * m_hat / (sqrt(v_hat) + eps)         自适应步长更新
 * 直观理解：梯度方向稳定 -> v 小 -> 步长大；梯度抖动剧烈 -> v 大 -> 步长自动变小。*/
static void adam_update(float *w, const float *g, float *m1, float *v1, size_t n, float lr, int t)
{
    const float b1 = ADAM_B1, b2 = ADAM_B2;            /* 两个滑动系数 */
    const float c1 = 1.0f - powf(b1, (float)t);        /* 一阶矩的偏差校正分母 */
    const float c2 = 1.0f - powf(b2, (float)t);        /* 二阶矩的偏差校正分母 */
    for (size_t i = 0; i < n; ++i) {                   /* 逐个参数更新 */
        float gi = g[i];                               /* 当前梯度 */
        m1[i] = b1 * m1[i] + (1.0f - b1) * gi;         /* 更新一阶矩 */
        v1[i] = b2 * v1[i] + (1.0f - b2) * gi * gi;    /* 更新二阶矩 */
        float mhat = m1[i] / c1;                       /* 偏差校正后的一阶矩 */
        float vhat = v1[i] / c2;                       /* 偏差校正后的二阶矩 */
        w[i] -= lr * mhat / (sqrtf(vhat) + ADAM_EPS);  /* 参数沿负梯度方向前进，步长自适应 */
    }
}

/* 对整个模型做一次 Adam 更新（遍历参数清单，每个张量更新一次）。*/
void ai_adam_step(Model *m, float lr)
{
    m->t++;                                            /* 更新步数加一（偏差校正需要它）*/
    for (int i = 0; i < m->nparam; ++i) {              /* 遍历每个张量 */
        Param *p = &m->par[i];                         /* 当前张量 */
        adam_update(p->w, p->g, p->m, p->v, p->n, lr, m->t); /* 用它自己的 w/g/m/v 做一步 Adam */
    }
}

/* ----------------------------------------------------------------------------
 * 六、采样与词表辅助
 * ---------------------------------------------------------------------------- */

/* 从词表某字节反查 id；语料里没出现过的字节回退到空格（再不行回退到 0）。*/
int ai_model_byte2id(const Model *m, uint8_t b)
{
    if (m->b2id[b] >= 0) return m->b2id[b];            /* 词表内有，直接用 */
    if (m->b2id[(uint8_t)' '] >= 0) return m->b2id[(uint8_t)' ']; /* 回退：空格 */
    return 0;                                          /* 再回退：编号 0 */
}

/* 按温度从 logits 采样一个 token id。
 *   temp 越小 -> 分布越尖锐 -> 越保守、越像训练语料；
 *   temp 越大 -> 分布越平坦 -> 越随机、越容易"胡言乱语"；
 *   temp <= 0 退化为贪心（永远取概率最大的那个）。*/
int ai_sample(const float *logits, int V, float temp)
{
    if (temp <= 0.0f) {                                /* 贪心模式：不需要随机数 */
        int best = 0;                                  /* 假设第 0 个最大 */
        for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i; /* 找最大 */
        return best;                                   /* 返回概率最高的 token */
    }

    float scaled[4096];                                /* 缩放后的指数值（词表最多 256，这里留足余量）*/
    float mx = logits[0] / temp;                       /* 除以温度：等价于把分布"变尖/变平" */
    for (int i = 1; i < V; ++i) {                      /* 找最大值用于数值稳定 */
        float v = logits[i] / temp;                    /* 温度缩放后的打分 */
        if (v > mx) mx = v;                            /* 更新最大值 */
    }
    float sum = 0.0f;                                  /* 指数和 */
    for (int i = 0; i < V; ++i) {                      /* 逐个计算 e^(z/temp - max) */
        scaled[i] = expf(logits[i] / temp - mx);       /* 数值安全的指数 */
        sum += scaled[i];                              /* 累加归一化分母 */
    }

    float r = ai_rand01() * sum;                       /* 在 [0, sum) 上均匀取一个点 */
    float acc = 0.0f;                                  /* 累积概率 */
    for (int i = 0; i < V; ++i) {                      /* 逆变换采样：落在哪一段就取哪个 token */
        acc += scaled[i];                              /* 加上当前 token 的概率质量 */
        if (r <= acc) return i;                        /* 落进当前区间，返回该 token */
    }
    return V - 1;                                      /* 浮点误差兜底：返回最后一个 token */
}

/* ----------------------------------------------------------------------------
 * 七、存盘与加载：纯文本模型文件（词表 + 权重 + Adam 状态一起保存）
 * ----------------------------------------------------------------------------
 * 为什么连优化器状态一起存？——微调/续训时，Adam 的"一阶矩/二阶矩"记录着
 * 每个参数最近的梯度走向。丢掉它，模型相当于从"冷启动的优化器"重新开始，
 * 前几十步的更新方向和步长都会跳一下；存下来才是真正的"接着上一次继续训"。
 *
 * 为什么用纯文本而不是二进制？——为了"看得见"：
 *   * 二进制里权重是一串无法辨认的字节，想查一个数只能再写个小工具去 dump；
 *   * 文本文件可以直接用记事本 / VS Code 打开、搜索、比较，排"梯度爆炸"
 *     "参数变成 0"这类毛病时肉眼扫一眼就知道，git diff 也能看懂；
 *   * 代价是文件体积约为二进制的 3 倍，加载时要多做一次"字符串 -> 浮点"的
 *     转换（14 万个数字大约几十毫秒，可以忽略）。
 * 关键细节：数字按 %.9g 打印。float 只有 24 位有效二进制位，最多需要 9 位
 * 十进制有效数字就能无误差还原（C11 的 FLT_DECIMAL_DIG = 9），所以
 *        存盘 -> 读回
 * 得到的是逐位完全相同的权重，训练的确定性（同种子同语料同结果）不会被破坏。
 *
 * 文件布局（格式标识 'CAIM3-text'，行尾一律是 '\n'）：
 *   # 注释...           以 '#' 开头的是纯注释，读取时整行跳过，可以随便加随便删
 *   format CAIM3-text   格式标识（第一行有效内容）
 *   version 1           格式版本号
 *   C/D/H/V             四个结构维度，各占一行
 *   arch transformer    架构（只有 Transformer 模型才有这一行；没有它 = 老的 MLP 模型）
 *   heads 4             注意力头数 A（同样只有 Transformer 才有）
 *   adam_steps 3000     Adam 已更新的步数（微调续训时要接着数下去）
 *   id2b 32 10 33 ...   词表：V 个 0..255 的整数，表示 id -> 原始字节
 *   E 104 32            数组段头：段名 + 行数 + 列数
 *   0.1 -0.2 ...        紧接着是"行数×列数"个数字，每行写 8 个
 *   W1 128 256          ……再依次写下面各个数组段
 * 段数 = 3 × 参数张量个数（每个张量写 权重 / Adam 一阶矩 / Adam 二阶矩 三段）：
 *   MLP：5 个张量 -> 15 段（E,W1,b1,W2,b2 各自的权重 + 一阶矩 + 二阶矩），与加入 Transformer 之前逐位相同；
 *   Transformer：22 个张量 -> 66 段（E,P,Wq,bq,Wk,bk,Wv,bv,Wo,bo,6 组 LayerNorm,Wf1,bf1,Wf2,bf2,Wout,bout 也是各自三段）。
 * 老文件没有 arch 行，按 MLP 处理——所以升级后旧的模型文件依然能被读进来。
 * ---------------------------------------------------------------------------- */

/* 每个数组段一行写多少个数字：8 个一行，肉眼好读，文本比对时也好定位 */
#define FLOATS_PER_LINE AI_FLOATS_PER_LINE

/* 一个 float 数组的"清单项"：段名、首地址、形状绑在一起。
 * 存盘和加载共用同一张表，就不会出现"写的时候按这个顺序、读的时候按那个顺序"的错。*/
typedef struct {
    const char *name;                                  /* 段名：会被写进文件用于识别，例如 "W1"、"mW1" */
    float      *p;                                     /* 该数组在内存里的首地址 */
    int         rows;                                  /* 行数（元素总数 = rows * cols）*/
    int         cols;                                  /* 列数 */
} FloatField;

/* 由参数清单生成 float 数组清单（顺序 = 文件里的书写顺序）。
 * 规则很简单，所以 MLP 的字节布局与改造前逐位相同：
 *   先写完所有张量的「权重」：E、W1、b1、W2、b2……
 *   再按张量顺序写「Adam 一阶矩 m 与二阶矩 v」：mE、vE、mW1、vW1、mb1、vb1……
 * MLP 的段名因此还是原来那 15 个名字（mE/vE/mW1/vW1/...），老文件照旧能读。*/
static int build_fields(const Model *m, FloatField *t)
{
    static char namebuf[2 * MAX_PARAMS][64];           /* 给 "m"+名字 / "v"+名字 构造出来的字符串留空间 */
    int n = 0;                                         /* 已登记的段数 */

    for (int i = 0; i < m->nparam; ++i) {              /* 第 1 遍：所有张量的权重本体 */
        const Param *p = &m->par[i];
        t[n++] = (FloatField){ p->name, p->w, p->rows, p->cols };
    }
    for (int i = 0; i < m->nparam; ++i) {              /* 第 2 遍：Adam 状态（每个张量先 m 后 v）*/
        const Param *p = &m->par[i];
        snprintf(namebuf[2 * i],     64, "m%s", p->name); /* 拼出段名，例如 "m"+"Wq" = "mWq" */
        snprintf(namebuf[2 * i + 1], 64, "v%s", p->name); /* 同上，例如 "vWq" */
        t[n++] = (FloatField){ namebuf[2 * i],     p->m, p->rows, p->cols }; /* 一阶矩 */
        t[n++] = (FloatField){ namebuf[2 * i + 1], p->v, p->rows, p->cols }; /* 二阶矩 */
    }
    return n;                                          /* 返回段数 = 3 × 张量个数 */
}

/* 维度合法性检查：文本文件是用户能直接改的，必须防住"手一抖把 V 改成 100000"这种误操作 */
static int dims_ok(int arch, int C, int D, int H, int V, int A)
{
    if (!(C > 0 && D > 0 && H > 0 && V > 0 &&      /* 四个维度都必须为正 */
          V <= 256 &&                                 /* 词表是字节级的，最多 256 */
          C <= 4096 && D <= 4096 && H <= 65536)) {    /* 其它维度给一个宽松上限 */
        return 0;                                     /* 基本维度不合法 */
    }
    if (arch == AI_ARCH_TF && (A < 1 || D % A != 0)) return 0; /* 多头注意力要求 D 能被头数整除 */
    return 1;                                         /* 通过 */
}

/* 把字节写成人能看懂的小标签（只用在词表注释里，不参与解析）*/
static const char *byte_label(uint8_t b, char *tmp, size_t cap)
{
    switch (b) {                                       /* 几个需要转义的字符单独处理 */
        case '\n': return "\\n";                       /* 换行 */
        case '\t': return "\\t";                       /* 制表符 */
        case '\r': return "\\r";                       /* 回车（语料清洗时已被丢弃，正常不会出现）*/
        default: break;                                /* 其它字节走下面的通用分支 */
    }
    if (b >= 32 && b < 127) {                          /* 可打印的 ASCII 字符 */
        tmp[0] = (char)b;                              /* 原样放进去 */
        tmp[1] = '\0';                                 /* 补上 C 字符串结尾 */
        return tmp;                                    /* 返回调用方给的临时缓冲 */
    }
    snprintf(tmp, cap, "0x%02x", (unsigned)b);         /* 其余字节（如 UTF-8 中文的首字节）用十六进制 */
    return tmp;                                        /* 返回十六进制字符串 */
}

/* 写一个 float 数组段：先写「段名 行数 列数」，再按每行 8 个把数字摊开 */
static int write_field(FILE *f, const FloatField *fd)
{
    if (fprintf(f, "\n%s %d %d\n", fd->name, fd->rows, fd->cols) < 0) return 0; /* 段头（前面空一行，视觉上分段）*/
    size_t n = (size_t)fd->rows * (size_t)fd->cols;    /* 元素总个数 */
    for (size_t i = 0; i < n; ++i) {                   /* 逐个元素写出去 */
        if (fprintf(f, "%.9g", (double)fd->p[i]) < 0) return 0; /* 9 位有效数字：float32 无误差往返所需位数 */
        if ((i + 1) % FLOATS_PER_LINE == 0 || i + 1 == n) { /* 到行尾或整段结束 */
            if (fputc('\n', f) == EOF) return 0;       /* 换行 */
        } else if (fputc(' ', f) == EOF) {             /* 还没到行尾 */
            return 0;                                  /* 写分隔空格失败 */
        }
    }
    return 1;                                          /* 成功 */
}

/* 解析一行里的十进制数字，最多读 need 个（用 strtod，所以 "1e-05" 这种写法也认）。
 * 返回：成功读到的个数；若内容不是数字、或数字个数超过 need，返回 -1。*/
static int parse_line_floats(const char *s, float *dst, size_t need)
{
    size_t n = 0;                                      /* 本行已读到的数字个数 */
    for (;;) {                                         /* 把一行里的数字全部读出来 */
        while (*s == ' ' || *s == '\t' || *s == '\r') ++s; /* 跳过空白字符 */
        if (*s == '\0') break;                         /* 行尾：正常结束 */
        if (n >= need) return -1;                      /* 数字比该段的容量还多：文件被改坏了 */
        char *endp = NULL;                             /* strtod 用它回传"读到哪一位为止" */
        double v = strtod(s, &endp);                   /* 解析一个十进制浮点数 */
        if (endp == s) return -1;                      /* 一个字符都没吃掉：这里根本不是数字 */
        if (!(v > -1e308 && v < 1e308)) return -1;     /* 拒绝 inf/nan：NaN 与任何数比较都为假，正好被这句挡住 */
        dst[n++] = (float)v;                           /* 收下这个数（double 转回 float）*/
        s = endp;                                      /* 从数字后面继续往后扫 */
    }
    return (int)n;                                     /* 返回本行读到的个数 */
}

int ai_model_save(const Model *m, const char *path)
{
    FloatField fd[MAX_FIELDS];                         /* 参数张量的数组段清单 */
    int nfd = build_fields(m, fd);                     /* 填好清单（顺序 = 文件里的书写顺序）*/
    /* 默认路径是 example/models/model.txt：目录可能还不存在，先把它建出来。
     * 这一句对任意 --model 路径都有效（例如 --model out/exp/a.txt 会创建 out/exp）。*/
    ai_mkdir_parent(path);                             /* 创建父目录，已存在则什么也不发生 */
    /* 用 "wb" 而不是 "w"：文本模式在 Windows 上会把 '\n' 自动变成 "\r\n"，
     * 那样同一个模型在两台机器上算出的 SHA256 会不一样。行尾由我们自己写，不受平台影响。*/
    FILE *f = fopen(path, "wb");                       /* 打开文件准备写 */
    if (f == NULL) {                                   /* 打不开（无权限 / 磁盘满 / 目录名被普通文件占用）*/
        fprintf(stderr, "[model] 无法写入模型文件: %s\n", path); /* 提示原因 */
        return -1;                                     /* 返回错误码 */
    }
    int ok = 1;                                        /* 累积"写成功"标记，中途变 0 就一直保持 0 */

    /* ---- 1. 说明性注释与格式头：以 '#' 开头，加载时整行跳过 ---- */
    ok = ok && fprintf(f,
        "# ================================================================\n"
        "# CAIM3-text —— 纯文本模型文件，可以直接用记事本 / VS Code 打开\n"
        "# 数字按 %%.9g 打印：float32 有 9 位有效数字就能无误差还原，\n"
        "# 所以「存盘 -> 读回」不改变任何权重，训练结果依旧逐位可复现。\n"
        "# 以 '#' 开头的行都是注释，可以随便改；真正被解析的是下面这些行。\n"
        "# ================================================================\n") >= 0;
    ok = ok && fprintf(f, "format %s\n", AI_FMT_ID) >= 0;    /* 格式标识：加载时先认这一行 */
    ok = ok && fprintf(f, "version %d\n", AI_FMT_VER) >= 0;  /* 格式版本号 */
    ok = ok && fprintf(f, "C %d\n", m->C) >= 0;        /* 上下文长度 C */
    ok = ok && fprintf(f, "D %d\n", m->D) >= 0;        /* 嵌入维度 D */
    ok = ok && fprintf(f, "H %d\n", m->H) >= 0;        /* 隐层宽度 H（Transformer：FFN 宽度）*/
    ok = ok && fprintf(f, "V %d\n", m->V) >= 0;        /* 词表大小 V */
    if (m->arch != AI_ARCH_MLP) {                      /* 只有非 MLP 才写这两行 —— MLP 文件保持一个字节不变 */
        ok = ok && fprintf(f, "arch %s\n", ai_arch_name(m->arch)) >= 0; /* 架构名，加载时据此重建网络 */
        ok = ok && fprintf(f, "heads %d\n", m->A) >= 0; /* 注意力头数 */
    }
    ok = ok && fprintf(f, "adam_steps %d\n", m->t) >= 0; /* Adam 步数：续训时从这一步接着数 */

    /* ---- 2. 词表：上面几行注释是给人看的，下面 id2b 那一行才是程序解析的 ---- */
    ok = ok && fprintf(f, "\n# 词表：%d 个 token（id -> 原始字节；不可打印的字节写成十六进制）\n",
                       m->V) >= 0;
    for (int i = 0; i < m->V; ++i) {                   /* 每行放 6 个，方便一眼对上号 */
        char lab[8];                                   /* 字节标签的临时缓冲 */
        if (i % 6 == 0) ok = ok && fprintf(f, "# ") >= 0; /* 行首加注释符，整行都不会被解析 */
        ok = ok && fprintf(f, "[%3d] %3u %-4s%s", i, (unsigned)m->id2b[i],
                           byte_label(m->id2b[i], lab, sizeof(lab)),
                           (i % 6 == 5 || i + 1 == m->V) ? "\n" : "") >= 0; /* 每满 6 个或词表末尾换行 */
    }
    ok = ok && fprintf(f, "\nid2b") >= 0;              /* 词表数据行：id2b 后面跟 V 个整数 */
    for (int i = 0; i < m->V; ++i) {                   /* 逐个写出去 */
        ok = ok && fprintf(f, " %u", (unsigned)m->id2b[i]) >= 0; /* 空格分隔 */
    }
    ok = ok && (fputc('\n', f) != EOF);                /* 行尾换行 */

    /* ---- 3. 15 个数组段（权重 + Adam 状态），顺序与 build_fields() 完全一致 ---- */
    for (int i = 0; i < nfd; ++i) {                    /* 逐段写 */
        ok = ok && write_field(f, &fd[i]);             /* 每段自己负责写头和数据 */
    }

    fclose(f);                                         /* 关闭文件，把缓冲刷到磁盘 */
    if (!ok) {                                         /* 中途写失败（磁盘写满等）*/
        fprintf(stderr, "[model] 写入模型文件不完整: %s\n", path); /* 提示 */
        return -1;                                     /* 返回错误码 */
    }
    return 0;                                          /* 成功 */
}

Model *ai_model_load(const char *path)
{
    size_t len = 0;                                    /* 文件总字节数 */
    uint8_t *buf = ai_read_file(path, &len);           /* 一次性把整个文本文件读进内存 */
    if (buf == NULL) {                                 /* 打不开 / 读不动 */
        fprintf(stderr, "[model] 无法读取模型文件: %s\n", path); /* 提示 */
        return NULL;                                   /* 失败返回 */
    }
    /* 第 1、2 版的模型文件是二进制的（魔数 CAIM1/CAIM2）。这里先认一下，
     * 好给出人话提示，而不是让下面的文本解析报出一堆莫名其妙的错误。*/
    if (len >= 5 && (memcmp(buf, "CAIM1", 5) == 0 || memcmp(buf, "CAIM2", 5) == 0)) {
        const char *magic = (memcmp(buf, "CAIM1", 5) == 0) ? "CAIM1" : "CAIM2"; /* 认出是哪一版 */
        fprintf(stderr, "[model] %s 是旧版二进制模型（魔数 %s），本版本只认纯文本模型（%s）\n",
                path, magic, AI_FMT_ID);               /* 说明为什么读不了（只打印路径，不打印二进制内容）*/
        free(buf);                                     /* 释放缓冲 */
        return NULL;                                   /* 失败返回 */
    }

    Model *m = NULL;                                   /* 读到维度并校验通过后才分配模型 */
    FloatField fd[MAX_FIELDS];                         /* 参数张量的数组段清单 */
    int   nfd = 0;                                     /* 清单里的段数 */
    int   nseen = 0;                                   /* 已经读到过的段数（判断文件是否完整）*/
    int   seen_fd[MAX_FIELDS];                         /* 每个段是否出现过（防止同一个段写两遍）*/
    int   seen_id2b = 0;                               /* 是否读到过词表行 */
    int   seen_dim = 0;                                /* 维度读到情况：按位记录 C/D/H/V 四种 */
    int   C = 0, D = 0, H = 0, V = 0;                  /* 从文件里读到的四个维度 */
    int   arch = AI_ARCH_MLP, A = DEF_HEADS;           /* 架构与头数：老文件没有这两行，默认就是 MLP */
    int   adam_steps = 0;                              /* Adam 步数（可选行，缺省当 0）*/
    float byte_tmp[256];                               /* 词表暂存：先按浮点读进来，最后再校验成字节 */
    float *dst = NULL;                                 /* 当前正在被填充的数组（NULL = 没有）*/
    const char *cur = "";                              /* 当前段的段名（报错时用）*/
    size_t dst_total = 0, dst_filled = 0;              /* 当前数组的元素总数 / 已填个数 */
    int    err = 0;                                    /* 出错标记：一旦置位就停止解析 */
    int    lineno = 0;                                 /* 行号（从 1 开始），出错时定位用 */
    for (int i = 0; i < MAX_FIELDS; ++i) seen_fd[i] = 0; /* 清空"已出现"标记 */

    /* ---- 逐行扫描：把整块缓冲当成多行文本，一行一行往下读 ---- */
    char *p = (char *)buf;                             /* 当前行首 */
    char *end = (char *)buf + len;                     /* 缓冲末尾（不含）*/
    while (!err && p < end) {                          /* 还有行没读完就继续 */
        lineno++;                                      /* 行号 +1 */
        char *eol = (char *)memchr(p, '\n', (size_t)(end - p)); /* 找本行的换行符 */
        char *next = eol ? eol + 1 : end;              /* 下一行的起点 */
        if (eol != NULL) *eol = '\0';                  /* 就地改写 '\n'：这样每一行都成为一条 C 字符串 */
        char *line = p;                                /* 本行内容 */
        p = next;                                      /* 游标推进到下一行 */

        while (*line == ' ' || *line == '\t' || *line == '\r') line++; /* 跳过行首空白 */
        if (*line == '\0' || *line == '#') continue;   /* 空行与注释行：直接跳过 */

        char key[32];                                  /* 存放行首的"名字"（最长的段名是 adam_steps，够用）*/
        int kn = 0;                                    /* 已取到的字符数 */
        const char *q = line;                          /* 读取游标 */
        while (*q != '\0' && *q != ' ' && *q != '\t' && *q != '\r' &&
               kn < (int)sizeof(key) - 1) {            /* 一直取到空白或行尾 */
            key[kn++] = *q++;                          /* 收下一个字符 */
        }
        key[kn] = '\0';                                /* 补上 C 字符串结尾 */
        while (*q == ' ' || *q == '\t') q++;           /* q 指向名字后面第一个有内容的字符 */

        /* ---- 情况 1：上一段数组还没读满 —— 本行必须是一串数字 ---- */
        if (dst != NULL) {                             /* 有段正在被填 */
            if (dst_filled >= dst_total) {             /* 已经读满了 */
                dst = NULL;                            /* 收工，让本行走下面的"新内容"逻辑 */
            } else {                                   /* 还差数字 */
                /* 注意：数据行的行首也是数字，会被上面"取名字"的循环当成 key 取走，
                 * 所以这里必须从整行 line 开头解析，不能用 q（q 已经跳过第一个数字了）。*/
                int got = parse_line_floats(line, dst + dst_filled, dst_total - dst_filled); /* 读本行 */
                if (got < 0) {                         /* 数字非法或个数过多 */
                    fprintf(stderr, "[model] 第 %d 行: %s 段的数字不合法（该段共需 %zu 个，还差 %zu 个）\n",
                            lineno, cur, dst_total, dst_total - dst_filled); /* 指出是哪个段 */
                    err = 1;                           /* 记下错误 */
                    break;                             /* 停止解析 */
                }
                dst_filled += (size_t)got;              /* 累加已读个数 */
                continue;                              /* 本行处理完，读下一行 */
            }
        }

        if (strcmp(key, "format") == 0) {               /* ---- 情况 2a：格式标识行 ---- */
            if (strncmp(q, AI_FMT_ID, strlen(AI_FMT_ID)) != 0) { /* 标识对不上 */
                fprintf(stderr, "[model] 这不是本平台的模型文件（format 行应为 '%s'）: %s\n",
                        AI_FMT_ID, path);              /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            continue;                                  /* 通过，读下一行 */
        }
        if (strcmp(key, "version") == 0) continue;     /* ---- 情况 2b：版本号目前只做记录 ---- */
        if (strcmp(key, "adam_steps") == 0) {          /* ---- 情况 2c：Adam 步数（可选行）---- */
            adam_steps = atoi(q);                      /* 取整数 */
            if (adam_steps < 0) adam_steps = 0;        /* 负数没有意义，归零 */
            continue;                                  /* 读下一行 */
        }
        if (key[0] != '\0' && key[1] == '\0' && strchr("CDHV", key[0]) != NULL) { /* ---- 情况 2d：四个维度 ---- */
            int v = atoi(q);                           /* 取整数值 */
            if (v <= 0) {                              /* 维度必须为正 */
                fprintf(stderr, "[model] 第 %d 行: 维度 %s 的值不合法\n", lineno, key); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            if (key[0] == 'C') { C = v; seen_dim |= 1; }      /* 上下文长度，标记"已见到" */
            else if (key[0] == 'D') { D = v; seen_dim |= 2; } /* 嵌入维度 */
            else if (key[0] == 'H') { H = v; seen_dim |= 4; } /* 隐层宽度 */
            else { V = v; seen_dim |= 8; }                    /* 词表大小 */
            continue;                                  /* 读下一行 */
        }
        if (strcmp(key, "arch") == 0) {                /* ---- 情况 2e：架构行（只有 Transformer 才有）---- */
            int a2 = ai_arch_parse(q);                 /* 把 "transformer" 这种名字转成编号 */
            if (a2 < 0) {                              /* 名字不认识 */
                fprintf(stderr, "[model] 第 %d 行: 不认识的架构 '%s'\n", lineno, q); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            arch = a2;                                 /* 记下架构，等下分配模型时用 */
            continue;                                  /* 读下一行 */
        }
        if (strcmp(key, "heads") == 0) {               /* ---- 情况 2f：注意力头数 ---- */
            A = atoi(q);                               /* 取整数 */
            if (A < 1) A = 1;                          /* 防御：至少一个头 */
            continue;                                  /* 读下一行 */
        }

        /* ---- 情况 3：走到这里说明本行是数据行（词表或数组段），先确保模型已按维度分配 ---- */
        if (m == NULL) {                               /* 第一次遇到数据行 */
            if (seen_dim != 15) {                      /* 15 = 二进制 1111，表示 C/D/H/V 都出现过了 */
                fprintf(stderr, "[model] 模型文件缺少 C/D/H/V 维度行: %s\n", path); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            if (!dims_ok(arch, C, D, H, V, A)) {       /* 维度不合理（例如手改成了天文数字，或 D 除不尽头数）*/
                fprintf(stderr, "[model] 模型维度异常（arch=%s C=%d D=%d H=%d V=%d heads=%d），拒绝加载\n",
                        ai_arch_name(arch), C, D, H, V, A); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            m = model_alloc(arch, V, C, D, H, A, NULL); /* 按文件里的维度与架构申请全部参数 */
            nfd = build_fields(m, fd);                 /* 填好数组段清单 */
        }

        /* ---- 情况 4：词表行：id2b 32 10 33 ...（V 个 0..255 的整数）---- */
        if (strcmp(key, "id2b") == 0) {
            if (seen_id2b) {                           /* 词表写了第二遍 */
                fprintf(stderr, "[model] 第 %d 行: id2b 重复出现\n", lineno); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            seen_id2b = 1;                             /* 标记已读到词表 */
            cur = "id2b";                              /* 报错时用它指认段名 */
            dst = byte_tmp;                            /* 先读进浮点暂存区（最后再校验成字节）*/
            dst_total = (size_t)m->V;                  /* 一共 V 个数 */
            dst_filled = 0;                            /* 已填 0 个 */
            int got = parse_line_floats(q, dst, dst_total); /* 本行剩下的内容就是数据 */
            if (got < 0) {                             /* 数字非法或个数过多 */
                fprintf(stderr, "[model] 第 %d 行: id2b 词表里的数字不合法\n", lineno); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止解析 */
            }
            dst_filled = (size_t)got;                  /* 记下已填个数（不够时靠后面的行继续补）*/
            continue;                                  /* 读下一行 */
        }

        /* ---- 情况 5：数组段头：段名 行数 列数 ---- */
        int hit = -1;                                  /* 命中的段下标（-1 = 没命中）*/
        for (int i = 0; i < nfd; ++i) {                /* 在清单里找同名段 */
            if (strcmp(key, fd[i].name) == 0) { hit = i; break; } /* 找到就记下来 */
        }
        if (hit < 0) {                                 /* 名字不认识 */
            fprintf(stderr, "[model] 第 %d 行: 无法识别的字段 '%s'\n", lineno, key); /* 提示 */
            err = 1;                                   /* 记下错误 */
            break;                                     /* 停止解析 */
        }
        if (seen_fd[hit]) {                            /* 同一段出现两次 */
            fprintf(stderr, "[model] 第 %d 行: 段 %s 重复出现\n", lineno, key); /* 提示 */
            err = 1;                                   /* 记下错误 */
            break;                                     /* 停止解析 */
        }
        int r = 0, c = 0;                              /* 文件里写的行数 / 列数 */
        if (sscanf(q, "%d %d", &r, &c) != 2) {         /* 段头后面必须正好跟两个整数 */
            fprintf(stderr, "[model] 第 %d 行: 段 %s 后面应该跟「行数 列数」\n", lineno, key); /* 提示 */
            err = 1;                                   /* 记下错误 */
            break;                                     /* 停止解析 */
        }
        if (r != fd[hit].rows || c != fd[hit].cols) {  /* 形状必须和维度算出来的完全一致 */
            fprintf(stderr, "[model] 第 %d 行: 段 %s 的形状应为 %d×%d，文件里写的是 %d×%d\n",
                    lineno, key, fd[hit].rows, fd[hit].cols, r, c); /* 提示 */
            err = 1;                                   /* 记下错误 */
            break;                                     /* 停止解析 */
        }
        seen_fd[hit] = 1;                              /* 标记该段已出现 */
        nseen++;                                       /* 已读到段数 +1 */
        cur = fd[hit].name;                            /* 记住当前段名 */
        dst = fd[hit].p;                               /* 接下来往这个数组里填数字 */
        dst_total = (size_t)r * (size_t)c;             /* 该段的元素总数 */
        dst_filled = 0;                                /* 从 0 开始填 */
    }

    /* ---- 收尾检查：文件必须完整，每个段都刚好读满 ---- */
    if (!err) {
        if (m == NULL) {                               /* 整个文件里没有一条数据行 */
            fprintf(stderr, "[model] 模型文件里没有任何数据行: %s\n", path); /* 提示 */
            err = 1;                                   /* 记下错误 */
        } else if (!seen_id2b) {                       /* 缺少词表：生成时无法把 id 还原成字符 */
            fprintf(stderr, "[model] 模型文件缺少 id2b 词表行: %s\n", path); /* 提示 */
            err = 1;                                   /* 记下错误 */
        } else if (nseen != nfd) {                     /* 15 个数组段没读全 */
            fprintf(stderr, "[model] 模型文件不完整：只读到 %d/%d 个数组段\n", nseen, nfd); /* 提示 */
            err = 1;                                   /* 记下错误 */
        } else if (dst != NULL && dst_filled < dst_total) { /* 最后一个段的数字不够 */
            fprintf(stderr, "[model] 第 %d 行: %s 段的数字没写完（还差 %zu 个）\n",
                    lineno, cur, dst_total - dst_filled); /* 提示 */
            err = 1;                                   /* 记下错误 */
        }
    }

    /* ---- 把浮点暂存的词表转成字节表，并重建"字节 -> id"反查表 ---- */
    if (!err) {
        for (int i = 0; i < 256; ++i) m->b2id[i] = -1; /* 先假定所有字节都不在词表里 */
        for (int i = 0; i < m->V; ++i) {               /* 逐个校验词表项 */
            double v = (double)byte_tmp[i];            /* 取出第 i 个 token 对应的字节值 */
            if (v < 0.0 || v > 255.0 || v != (double)(int)v) { /* 必须是 0..255 的整数 */
                fprintf(stderr, "[model] 词表里出现非字节值 %g（第 %d 项）\n", v, i); /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止校验 */
            }
            uint8_t b = (uint8_t)v;                    /* 转成真正的字节 */
            if (m->b2id[b] >= 0) {                     /* 同一个字节出现在两个 id 上：词表自相矛盾 */
                fprintf(stderr, "[model] 词表里有重复字节 0x%02x（id %d 与 id %d）\n",
                        (unsigned)b, m->b2id[b], i);   /* 提示 */
                err = 1;                               /* 记下错误 */
                break;                                 /* 停止校验 */
            }
            m->id2b[i] = b;                            /* id -> 字节 */
            m->b2id[b] = i;                            /* 字节 -> id（反查表由正向表推出来，不必单独存盘）*/
        }
        m->t = adam_steps;                             /* 恢复 Adam 步数，续训时接着数 */
    }

    if (err) {                                         /* 有任何一处出错：绝不能返回半个模型 */
        fprintf(stderr, "[model] 模型文件解析失败: %s\n", path); /* 提示 */
        ai_model_free(m);                              /* 释放可能已分配的内存（NULL 时函数内部已判空）*/
        free(buf);                                     /* 释放文件缓冲 */
        return NULL;                                   /* 失败返回 */
    }
    free(buf);                                         /* 释放文件缓冲 */
    return m;                                          /* 返回可用的模型 */
}

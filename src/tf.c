/* ============================================================================
 * tf.c —— 单块 Transformer（注意力机制）的前向与反向传播
 * ----------------------------------------------------------------------------
 * 这一块网络回答的问题是：预测下一个字符时，前面那 C 个字符该怎么"互相看"？
 *
 *   ctx[0..C-1]（前 C 个字符的 id）
 *        |
 *        |  字符嵌入查表 + 位置嵌入相加
 *        v
 *      xe : C×D   第 i 行 = "第 i 个位置的字符是谁" + "它是第几个位置"
 *        |
 *        |  LayerNorm1（每个位置各自做归一化，不跨位置）
 *        v
 *      a1 : C×D
 *        |
 *        |  三个线性投影：Q = a1·Wq+bq，K = a1·Wk+bk，V = a1·Wv+bv
 *        v
 *      q,k,v : 各 C×D
 *        |
 *        |  拆成 A 个头（每头 D/A 维），每个头独立决定"谁该看谁"：
 *        |     打分 score[i][j] = q_i · k_j / sqrt(D/A)   （只允许 j <= i）
 *        |     softmax 得到权重 attn[i][j]
 *        |     out_i = Σ_j attn[i][j] · v_j
 *        v
 *      ao : C×D   各头的结果按维度拼回
 *        |
 *        |  再乘 Wo 加 bo，把不同头的信息混合起来
 *        v
 *      o  : C×D
 *        |
 *        |  残差1：x1 = xe + o   <- 让梯度能直通浅层，是 Transformer 能堆深的关键
 *        |  LayerNorm2
 *        |  FFN：ff = ReLU(a2·Wf1+bf1)，fo = ff·Wf2+bf2   （逐位置做，不跨位置交流）
 *        |  残差2：x2 = x1 + fo
 *        |  末端 LayerNorm
 *        v
 *      hf : D   只取最后一个位置的向量（它已经"看过"前面所有字符）
 *        |
 *        |  输出投影 logits = Wout·hf + bout
 *        v
 *      logits : V  ->  softmax  ->  probs
 *
 * 与 MLP 最本质的区别就是那张 attn 矩阵：MLP 把 C 个字符的信息压平成一个 C*D
 * 的大向量再去乘 H×(C*D) 的矩阵，每个字符"看到什么"完全由权重矩阵写死；而这里
 * 每个位置自己决定"我该从前面哪些位置取多少信息"，权重是随输入内容实时算出来的，
 * 所以同样的参数量下感受野更灵活（参数量对比见 README 第 7 节实测）。
 *
 * 反向传播：本文件逐个算子手写链式法则，每个算子上方都注明了用它算出来的公式。
 * 对错不靠肉眼——`ai gradcheck` 会用有限差分把每个梯度都验一遍（见 train.c）。
 * ============================================================================ */
#include "ai.h"                        /* 公共声明：Model / Cache / 各种常量 */

/* ----------------------------------------------------------------------------
 * 一、通用小算子（线性层 + LayerNorm）
 * ----------------------------------------------------------------------------
 * 这两个算子被下面复用了很多次，单独抽出来既少写重复代码，也让反向公式只推一遍。
 * ---------------------------------------------------------------------------- */

/* 线性层前向：y = x·Wᵀ + b，其中 x 是 n 行 in 列，W 是 out 行 in 列，y 是 n 行 out 列。
 * 用一维数组按行优先存放：x[i*in+d]、w[o*in+d]、y[i*out+o]。
 * 写成这样而不是"矩阵乘"，是为了让每个下标都看得见：
 *   - 第 o 个输出的第 d 个权重在 w[o*in+d]，反向传播时 dW 与 dx 的公式才不会写反。*/
static void linear(const float *x, const float *w, const float *b, float *y,
                   int n, int in, int out)
{
    for (int i = 0; i < n; ++i) {                  /* 逐个"位置"（Transformer 里是位置，MLP 里只有 1 行）*/
        const float *xi = x + (size_t)i * (size_t)in;   /* 该位置的输入向量首地址 */
        float       *yi = y + (size_t)i * (size_t)out;  /* 该位置的输出向量首地址 */
        for (int o = 0; o < out; ++o) {            /* 输出向量的每一维 */
            const float *wr = w + (size_t)o * (size_t)in; /* W 的第 o 行 = 这一维的全部权重 */
            float s = b[o];                        /* 累加器先放偏置 */
            for (int d = 0; d < in; ++d) s += wr[d] * xi[d]; /* 内积就是"加权求和" */
            yi[o] = s;                             /* 写回 */
        }
    }
}

/* 线性层反向：已知 dy = dL/dy，算出三个梯度：
 *   dW[o][d] += Σ_i dy[i][o] * x[i][d]       （权重梯度 = 输出梯度 × 输入值）
 *   db[o]    += Σ_i dy[i][o]                 （偏置梯度 = 输出梯度和）
 *   dx[i][d] += Σ_o W[o][d] * dy[i][o]       （把梯度"回传"给输入，多条路径会叠加）
 * 注意三个都写 +=：dW/db 要跨 batch 累积；dx 由调用方先 memset 清零，因为同一块
 * 缓冲可能被多个算子写入（这正是历史上漏清零踩过坑的地方，见 README 第 10 节）。*/
static void linear_backward(const float *x, const float *w, const float *dy,
                            float *dw, float *db, float *dx,
                            int n, int in, int out)
{
    for (int i = 0; i < n; ++i) {                  /* 逐个位置 */
        const float *xi  = x + (size_t)i * (size_t)in;   /* 该位置的输入 */
        const float *dyi = dy + (size_t)i * (size_t)out; /* 该位置的输出梯度 */
        float       *dxi = dx + (size_t)i * (size_t)in;  /* 该位置的输入梯度 */
        for (int o = 0; o < out; ++o) {            /* 逐个输出维度 */
            float g = dyi[o];                      /* 这一维的梯度 */
            float *dwr = dw + (size_t)o * (size_t)in; /* W 第 o 行的梯度 */
            db[o] += g;                            /* 偏置梯度累积 */
            for (int d = 0; d < in; ++d) {         /* 逐个输入维度 */
                dwr[d] += g * xi[d];               /* dW[o][d] += dy*o × x*d */
                dxi[d] += w[(size_t)o * (size_t)in + d] * g; /* dx += W[o][d] × dy[o] */
            }
        }
    }
}

/* LayerNorm 前向：把每个位置的 D 维向量各自标准化，再用两个可学习参数拉回来：
 *     y = γ ⊙ (x - μ)/√(σ²+ε) + β
 * "每个位置独立"是关键：它不跨位置混合信息，只把数值尺度规范到稳定区间，
 * 让后面的矩阵乘不至于因为某一层数值忽大忽小而不稳（这也是 Transformer 里
 * 偏置参数能起作用、残差能相加的前提：两者尺度得匹配）。
 * μ 和 1/σ 会被存进 mu[]/inv[]，因为反向传播要拿它们。*/
static void ln_forward(const float *x, float *y, const float *g, const float *b,
                       float *mu, float *inv, int n, int D)
{
    for (int i = 0; i < n; ++i) {                  /* 逐个位置 */
        const float *xi = x + (size_t)i * (size_t)D;
        float mean = 0.0f;                         /* 均值累加器 */
        for (int d = 0; d < D; ++d) mean += xi[d]; /* 先把这一行的所有分量加起来 */
        mean /= (float)D;                          /* 除以维数得到均值 μ */
        float var = 0.0f;                          /* 方差累加器 */
        for (int d = 0; d < D; ++d) {              /* 再算每个分量偏离均值多少 */
            float t = xi[d] - mean;                /* 偏移量 */
            var += t * t;                          /* 平方后累加 */
        }
        var /= (float)D;                           /* 平均平方偏差 = 方差 σ² */
        float iv = 1.0f / sqrtf(var + LN_EPS);     /* 1/√(σ²+ε)：加 ε 防止方差为 0 时除以 0 */
        mu[i] = mean;                              /* 记下 μ，反向要用 */
        inv[i] = iv;                               /* 记下 1/σ，反向要用 */
        float *yi = y + (size_t)i * (size_t)D;
        for (int d = 0; d < D; ++d) {              /* 标准化 + 缩放平移 */
            yi[d] = g[d] * (xi[d] - mean) * iv + b[d]; /* (x-μ)/σ 乘以 γ 再加 β */
        }
    }
}

/* LayerNorm 反向。推导（对每个位置独立成立，设 xn = (x-μ)/σ）：
 *   dγ[d] = Σ_i dy[i][d] * xn[i][d]                     （γ 的梯度 = 输出梯度 × 归一化值）
 *   dβ[d] = Σ_i dy[i][d]                                （β 的梯度 = 输出梯度之和）
 *   dx[i][d] = (1/σ)·( u[d] - mean_d(u) - xn[i][d]·mean_d(u·xn) )   其中 u[d] = γ[d]·dy[i][d]
 * 最后那一长串是因为 μ 和 σ 本身也是 x 的函数：x 变一点点，μ、σ 都会跟着变，
 * 所以求 dx 时必须把"通过 μ"和"通过 σ"两条间接路径也算进去（即减去两个均值项）。*/
static void ln_backward(const float *dy, const float *x, const float *g,
                        float *dg, float *db, const float *mu, const float *inv,
                        float *dx, int n, int D)
{
    for (int i = 0; i < n; ++i) {                  /* 逐个位置（公式里对 i 求和的项在这里是"每个 i 各算一份"）*/
        const float *xi  = x + (size_t)i * (size_t)D;   /* 该位置的原始输入 */
        const float *dyi = dy + (size_t)i * (size_t)D;  /* 该位置的输出梯度 */
        float       *dxi = dx + (size_t)i * (size_t)D;  /* 该位置的输入梯度（累加）*/
        float mean_u = 0.0f, mean_ux = 0.0f;       /* 两个中间均值：mean(u) 与 mean(u·xn) */
        for (int d = 0; d < D; ++d) {              /* 第一遍：求均值和参数梯度 */
            float xn = (xi[d] - mu[i]) * inv[i];   /* 归一化后的输入（用存下的 μ、1/σ 直接重算）*/
            float u  = g[d] * dyi[d];              /* 记 u[d] = γ[d]·dy[d] */
            mean_u  += u;                          /* 累加 u */
            mean_ux += u * xn;                     /* 累加 u·xn */
            dg[d] += dyi[d] * xn;                  /* γ 梯度累积 */
            db[d] += dyi[d];                       /* β 梯度累积 */
        }
        mean_u  /= (float)D;                       /* u 的均值 */
        mean_ux /= (float)D;                       /* u·xn 的均值 */
        for (int d = 0; d < D; ++d) {              /* 第二遍：算对输入的梯度 */
            float xn = (xi[d] - mu[i]) * inv[i];   /* 再重算一次 xn（省内存，不算大开销）*/
            dxi[d] += inv[i] * (g[d] * dyi[d] - mean_u - xn * mean_ux); /* 完整公式 */
        }
    }
}

/* 按"参数值指针"反查它的梯度指针。
 * 这样做是为了不在本文件里硬编码"Wq 是 m->par[几]"：只要拿 m->Wq 传进来，
 * 就能找到对应的梯度数组。增删参数时 tf.c 一行都不用改——历史上正是在
 * "新增一个数组却漏改某处"上踩过坑，所以这里用查表代替写死下标。*/
static float *grad_of(const Model *m, const float *w)
{
    for (int i = 0; i < m->nparam; ++i)            /* 遍历参数清单 */
        if (m->par[i].w == w) return m->par[i].g;  /* 地址相同即同一个张量，返回它的梯度 */
    return NULL;                                   /* 理论上不会走到这里（找不到就是程序 bug）*/
}

/* ----------------------------------------------------------------------------
 * 二、前向传播
 * ---------------------------------------------------------------------------- */

/* 单块 Transformer 前向：把 ctx 里的 C 个 token 变成下一个 token 的概率分布，存进缓存 c。*/
void tf_forward(const Model *m, Cache *c, const int32_t *ctx)
{
    const int C = m->C, D = m->D, H = m->H, V = m->V, A = m->A; /* 各维度取出来，后面少写 m-> */
    const int dh = D / A;                          /* 每个头分到多少维（ai_model_new 已保证能整除）*/
    const float scale = 1.0f / sqrtf((float)dh);   /* 点积注意力的缩放因子 1/√d_head */
    /* 三个 LayerNorm 的统计量各占 2C 个数（先 μ 后 1/σ），三段拼在 c->lnst 里 */
    float *mu1 = c->lnst,            *iv1 = c->lnst + C;     /* LN1 的 μ、1/σ */
    float *mu2 = c->lnst + 2 * C,    *iv2 = c->lnst + 3 * C; /* LN2 的 μ、1/σ */
    float *muf = c->lnst + 4 * C,    *ivf = c->lnst + 5 * C; /* 末端 LN 的 μ、1/σ（只用到第 0 个）*/

    for (int i = 0; i < C; ++i) c->ctx[i] = ctx[i]; /* 记下上下文 id：反向要把梯度写回嵌入表 */

    /* 第 1 步：字符嵌入查表 + 位置嵌入相加。
     * 位置嵌入是必须的——注意力本身对顺序"无感"（把它俩交换结果一样），
     * 所以得额外告诉模型"这是第几个位置"，否则语序信息就丢了。*/
    for (int i = 0; i < C; ++i) {                  /* 逐个位置 */
        const float *e = m->E + (size_t)ctx[i] * (size_t)D; /* 第 ctx[i] 个字符的嵌入向量 */
        const float *p = m->P + (size_t)i * (size_t)D;      /* 第 i 个位置的嵌入向量 */
        float       *y = c->xe + (size_t)i * (size_t)D;     /* 写进 xe 的第 i 行 */
        for (int d = 0; d < D; ++d) y[d] = e[d] + p[d];     /* 两个向量逐元素相加 */
    }

    /* 第 2 步：LN1 —— 注意力的输入先归一化 */
    ln_forward(c->xe, c->a1, m->lng1, m->lnb1, mu1, iv1, C, D);

    /* 第 3 步：Q、K、V 三个投影。
     * Q 是"我要找什么"，K 是"我能提供什么"，两者内积大就说明匹配；
     * V 是"匹配上之后真正被取走的内容"（打分和取内容分开，表达力更强）。*/
    linear(c->a1, m->Wq, m->bq, c->q,  C, D, D);   /* 查询 */
    linear(c->a1, m->Wk, m->bk, c->kk, C, D, D);   /* 键 */
    linear(c->a1, m->Wv, m->bv, c->vv, C, D, D);   /* 值 */

    /* 第 4 步：因果多头注意力。
     * "多头"= 把 D 维切成 A 份各自算注意力，让不同的头可以分别关注不同东西
     *        （比如一个头盯相邻字符、另一个头盯标点），最后再拼回来。
     * "因果"= 第 i 个位置只能看 j <= i（看后面就等于偷看答案，生成时会作弊）。*/
    for (int h = 0; h < A; ++h) {                  /* 逐个注意力头 */
        const int off = h * dh;                    /* 这个头在 D 维里的起始偏移 */
        float *at = c->attn + (size_t)h * C * C;   /* 本头的权重矩阵 C×C（行=当前位置 i，列=被看的位置 j）*/
        for (int i = 0; i < C; ++i) {              /* 逐个位置 i：它要决定"我看谁、各看多少" */
            const float *qi = c->q + (size_t)i * D + off; /* 本位置属于本头的 dh 维查询向量 */
            float *row = at + (size_t)i * C;       /* 权重矩阵的第 i 行 */
            float mx = 0.0f;                       /* 这一行打分的最大值：softmax 要先减掉它防 expf 溢出 */
            for (int j = 0; j <= i; ++j) {         /* 只允许看 j <= i（含自己）——这就是"因果"掩码 */
                const float *kj = c->kk + (size_t)j * D + off; /* 位置 j 属于本头的键向量 */
                float s = 0.0f;                    /* 内积累加器 */
                for (int t = 0; t < dh; ++t) s += qi[t] * kj[t]; /* q_i · k_j：两个向量越像分数越高 */
                s *= scale;                        /* 除以 √d_head：维数越大内积越大，必须缩放回同一量级 */
                row[j] = s;                        /* 打分暂时存在 row 里，下面原地变成权重，省一块临时内存 */
                if (j == 0 || s > mx) mx = s;      /* 顺手求出这一行的最大值 */
            }
            for (int j = i + 1; j < C; ++j) row[j] = ATT_MASK; /* 未来的位置打分成"负无穷"（掩码）*/
            float sum = 0.0f;                      /* 指数和，用于归一化 */
            for (int j = 0; j < C; ++j) {          /* 一整行做 softmax（含被掩码的项）*/
                float e = expf(row[j] - mx);       /* e^(-1e30 - mx) 会精确地变成 0，掩码就这样生效了 */
                row[j] = e;                        /* 原地覆盖成指数值 */
                sum += e;                          /* 累加 */
            }
            for (int j = 0; j < C; ++j) row[j] /= sum; /* 除以总和：这一行的注意力权重之和为 1 */
        }
        for (int i = 0; i < C; ++i) {              /* 用权重把各位置的值 V 加权取回来 */
            float *out = c->ao + (size_t)i * D + off; /* 写进"多头拼接输出"里属于本头的那一段 */
            for (int t = 0; t < dh; ++t) {         /* 逐维求加权和 */
                float s = 0.0f;                    /* 累加器 */
                for (int j = 0; j < C; ++j)        /* 遍历所有位置（掩码位置的权重是 0，加了也不影响）*/
                    s += at[(size_t)i * C + j] * c->vv[(size_t)j * D + off + t];
                out[t] = s;                        /* 注意力输出：正是"历史信息的加权混合" */
            }
        }
    }

    /* 第 5 步：多头拼接之后再乘 Wo 加 bo —— 让不同头之间能互相交流、融合 */
    linear(c->ao, m->Wo, m->bo, c->o, C, D, D);

    /* 第 6 步：残差 1：x1 = xe + o。
     * 那个"+"号就是残差连接：反向传播时梯度可以沿它原样直通浅层，不必穿过层层矩阵乘，
     * 这是深层网络能训得动的关键技巧之一（本项目只有一块，但结构上已经具备了）。*/
    for (size_t k = 0; k < (size_t)C * (size_t)D; ++k) c->x1[k] = c->xe[k] + c->o[k];

    /* 第 7 步：LN2 + FFN（前馈网络）。
     * FFN 就是"两层全连接 + ReLU"：先把 D 维升到 H 维（多想一些中间特征），再压回 D 维。
     * 它对每个位置独立做、不跨位置交流——跨位置的信息交换已经交给注意力完成了。*/
    ln_forward(c->x1, c->a2, m->lng2, m->lnb2, mu2, iv2, C, D); /* LN2：先归一化 */
    linear(c->a2, m->Wf1, m->bf1, c->ff, C, D, H);              /* 升维：D -> H */
    for (size_t k = 0; k < (size_t)C * (size_t)H; ++k) {        /* ReLU 非线性：负数一律截断成 0 */
        if (c->ff[k] < 0.0f) c->ff[k] = 0.0f;                   /* max(0, x) */
    }
    linear(c->ff, m->Wf2, m->bf2, c->fo, C, H, D);              /* 降维：H -> D */

    /* 第 8 步：残差 2：x2 = x1 + fo */
    for (size_t k = 0; k < (size_t)C * (size_t)D; ++k) c->x2[k] = c->x1[k] + c->fo[k];

    /* 第 9 步：末端 LayerNorm，然后只取最后一个位置。
     * 为什么只要最后一位：它这一行在注意力里"看过"了前面所有位置（j <= i，而它就是 i 的最大值），
     * 所以它的向量已经装下了整段上下文的摘要，正是我们要拿去预测下一个字符的东西。
     * 前面 7 行这一轮用不上，所以这里 n=1，只归一化最后一行——省下 C-1 行的
     * 两次 D 维归约；反过来的第 3 步也只对这一行求梯度（见 tf_backward 第 3 步）。*/
    ln_forward(c->x2 + (size_t)(C - 1) * D, c->hf, m->lngf, m->lnbf, muf, ivf, 1, D);

    /* 第 10 步：输出投影 D -> V，把 D 维向量映射成词表里每个字符的打分 */
    linear(c->hf, m->Wout, m->bout, c->logits, 1, D, V);

    /* 第 11 步：softmax，把打分变成概率分布（复用了 model.c 里那个数值稳定实现）*/
    ai_softmax(c->logits, c->probs, V);
}

/* ----------------------------------------------------------------------------
 * 三、反向传播
 * ----------------------------------------------------------------------------
 * 整体顺序是前向的严格逆序：从损失出发，一路退回到输入。
 * 三条通用规则贯穿全篇，记住它们就不容易写错：
 *   R1. 每进入一块新缓冲的"汇聚点"（会被多个算子写入的梯度数组），先 memset 清零再累加；
 *       （历史上 MLP 的 dx 忘记清零导致训练直接爆炸，就是踩在这个坑上）
 *   R2. 线性层反向就是 linear_backward，LayerNorm 反向就是 ln_backward，不重复推导；
 *   R3. 用到某个张量的梯度时，一律用 grad_of(m, m->某某) 现查，不写死数组下标。
 * ---------------------------------------------------------------------------- */

/* 单块 Transformer 反向：算出本样本的损失，并把所有参数的梯度累加到各自的 g 数组上。
 * 只"累积"，不清零、不更新——清零与 Adam 更新由 train.c 按 batch 节奏调用。*/
float tf_backward(Model *m, Cache *c, int target)
{
    const int C = m->C, D = m->D, H = m->H, V = m->V, A = m->A; /* 维度 */
    const int dh = D / A;                          /* 每个头的维数 */
    const float scale = 1.0f / sqrtf((float)dh);   /* 与第 4 步相同的缩放因子（求导时要乘回来）*/
    float *mu1 = c->lnst,            *iv1 = c->lnst + C;     /* LN1 存下的 μ、1/σ */
    float *mu2 = c->lnst + 2 * C,    *iv2 = c->lnst + 3 * C; /* LN2 存下的 μ、1/σ */
    float *muf = c->lnst + 4 * C,    *ivf = c->lnst + 5 * C; /* 末端 LN 存下的 μ、1/σ */

    float loss = -logf(c->probs[target] + LOSS_FLOOR); /* 交叉熵：目标字符的概率越低，损失越大 */
    /* 加 LOSS_FLOOR 是防止概率被算成 0 时 logf(0) 变成 -inf（那时梯度就全是 NaN 了）*/

    /* 第 1 步：softmax 与交叉熵合在一起求导，结果出奇地简洁：dlogits[v] = 概率 - 是否命中 */
    for (int v = 0; v < V; ++v) c->dlogits[v] = c->probs[v] - (v == target ? 1.0f : 0.0f);

    /* 第 2 步：输出投影反向（只有 1 行：末端 LN 之后只用最后一个位置）*/
    memset(c->dhf, 0, sizeof(float) * (size_t)D);  /* dL/dhf 会被累加，先清零 */
    linear_backward(c->hf, m->Wout, c->dlogits, grad_of(m, m->Wout), grad_of(m, m->bout),
                    c->dhf, 1, D, V);              /* 把 hf 当作"1 行输入"，顺带算出 dWout、dbout */

    /* 第 3 步：末端 LayerNorm 反向。前向只算了最后一行，所以这里也只对最后一行求梯度。*/
    memset(c->dx2, 0, sizeof(float) * (size_t)C * D); /* dL/dx2 先清零：只有最后一行会被写上非零值 */
    ln_backward(c->dhf, c->x2 + (size_t)(C - 1) * D, m->lngf, grad_of(m, m->lngf), grad_of(m, m->lnbf),
                muf, ivf, c->dx2 + (size_t)(C - 1) * D, 1, D); /* n=1：只处理最后一行 */

    /* 第 4 步：残差 2（x2 = x1 + fo）反向。"+"号把梯度原样分给两边：*/
    memcpy(c->dx1, c->dx2, sizeof(float) * (size_t)C * D); /* 一路给 x1（先收下，后面还要继续累加）*/
    memset(c->dff, 0, sizeof(float) * (size_t)C * H);      /* dL/dff 会被累加，先清零 */
    linear_backward(c->ff, m->Wf2, c->dx2, grad_of(m, m->Wf2), grad_of(m, m->bf2),
                    c->dff, C, H, D);                      /* 另一路给 fo：dL/dfo 就等于 dx2 */

    /* 第 5 步：ReLU 反向。它的导数只有 0 或 1：前向被截断成 0 的位置，梯度到此为止。
     * c->ff 里存的就是 ReLU 之后的值，所以"<= 0"就等价于"当时被截断了"。*/
    for (size_t k = 0; k < (size_t)C * (size_t)H; ++k) if (c->ff[k] <= 0.0f) c->dff[k] = 0.0f;

    /* 第 6 步：FFN 第一层（D -> H 的线性层）反向，得到 dWf1、dbf1 和 dL/da2 */
    memset(c->da2, 0, sizeof(float) * (size_t)C * D);      /* dL/da2 会被累加，先清零 */
    linear_backward(c->a2, m->Wf1, c->dff, grad_of(m, m->Wf1), grad_of(m, m->bf1),
                    c->da2, C, D, H);                      /* n=C，输入维 D，输出维 H */

    /* 第 7 步：LN2 反向，梯度累加进 x1。
     * 注意是"累加"而不是"赋值"：x1 同时喂给了 LN2 和第二个残差，两条路径的梯度都要算上。*/
    ln_backward(c->da2, c->x1, m->lng2, grad_of(m, m->lng2), grad_of(m, m->lnb2),
                mu2, iv2, c->dx1, C, D);

    /* 第 8 步：残差 1（x1 = xe + o）反向。
     * 因为 x1 = xe + o，所以"对 o 的梯度"和"对 x1 的梯度"完全是同一个东西，
     * 直接拿 c->dx1 当注意力子层输出的梯度用，不必再抄一份。*/
    memset(c->dao, 0, sizeof(float) * (size_t)C * D);      /* dL/dao 会被累加，先清零 */
    linear_backward(c->ao, m->Wo, c->dx1, grad_of(m, m->Wo), grad_of(m, m->bo),
                    c->dao, C, D, D);                      /* 得到 dWo、dbo 与 dL/dao */

    /* 第 9 步：注意力反向，也就是前向第 4 步的逆运算，分三小块（9a / 9b / 9c）。*/
    memset(c->dq,   0, sizeof(float) * (size_t)C * D);     /* 这三个梯度会被很多 (i,j) 反复累加 */
    memset(c->dk,   0, sizeof(float) * (size_t)C * D);
    memset(c->dv,   0, sizeof(float) * (size_t)C * D);
    memset(c->dattn, 0, sizeof(float) * (size_t)A * C * C); /* 权重梯度同理 */
    for (int h = 0; h < A; ++h) {                          /* 逐个头 */
        const int off = h * dh;                            /* 本头在 D 维里的偏移 */
        const float *at  = c->attn  + (size_t)h * C * C;   /* 前向存下的权重 */
        float       *dat = c->dattn + (size_t)h * C * C;   /* 本头的权重梯度 */
        /* --- 9a：加权求和 out_i = Σ_j at[i][j]·v_j 的反向 --- */
        for (int i = 0; i < C; ++i) {                      /* 逐个位置 */
            const float *dout = c->dao + (size_t)i * D + off; /* 本位置本头输出的梯度 */
            float       *row  = dat    + (size_t)i * C;       /* 权重梯度矩阵的第 i 行 */
            for (int j = 0; j <= i; ++j) {                 /* 只需处理 j <= i：掩码位置的权重恒为 0，梯度自然是 0 */
                float aij = at[(size_t)i * C + j];         /* 前向算出的权重 */
                float s = 0.0f;                            /* 累加器 */
                for (int t = 0; t < dh; ++t) {             /* 逐维 */
                    s += dout[t] * c->vv[(size_t)j * D + off + t];        /* dat[i][j] = Σ_t dout[t]·v[j][t] */
                    c->dv[(size_t)j * D + off + t] += aij * dout[t];      /* dv[j][t] += at[i][j]·dout[t] */
                }
                row[j] = s;                                /* 每个 (i,j) 只访问一次，直接赋值即可 */
            }
        }
        /* --- 9b：softmax 反向（每行独立，权重和为 1 的那个 softmax）---
         * 公式：dscore[j] = at[j]·(dat[j] - Σ_k at[k]·dat[k])。
         * 那个减项就是"归一化"带来的连带影响：某一项变大会让其它项变小。*/
        for (int i = 0; i < C; ++i) {                      /* 逐行 */
            const float *row_at = at  + (size_t)i * C;     /* 前向权重 */
            float       *row_d  = dat + (size_t)i * C;     /* 权重梯度 */
            float dot = 0.0f;                              /* Σ_k at[k]·dat[k] */
            for (int j = 0; j <= i; ++j) dot += row_at[j] * row_d[j]; /* 只有 j<=i 的项非零，但写成整个 j 也可以 */
            /* --- 9c：打分反向，并把梯度写回 dq / dk --- */
            for (int j = 0; j <= i; ++j) {                 /* 逐列 */
                float ds = row_at[j] * (row_d[j] - dot) * scale; /* dscore = at·(dat - dot)，再补上 √d_head 的倒数 */
                const float *qi = c->q + (size_t)i * D + off;    /* 前向的 q_i */
                for (int t = 0; t < dh; ++t) {             /* 逐维 */
                    c->dq[(size_t)i * D + off + t] += ds * c->kk[(size_t)j * D + off + t]; /* dq[i] += ds·k[j] */
                    c->dk[(size_t)j * D + off + t] += ds * qi[t];                          /* dk[j] += ds·q[i] */
                }
            }
        }
    }

    /* 第 10 步：Q / K / V 三个投影反向。三路梯度都汇进同一块 da1，所以必须累加。*/
    memset(c->da1, 0, sizeof(float) * (size_t)C * D);      /* dL/da1 先清零 */
    linear_backward(c->a1, m->Wq, c->dq, grad_of(m, m->Wq), grad_of(m, m->bq), c->da1, C, D, D);
    linear_backward(c->a1, m->Wk, c->dk, grad_of(m, m->Wk), grad_of(m, m->bk), c->da1, C, D, D);
    linear_backward(c->a1, m->Wv, c->dv, grad_of(m, m->Wv), grad_of(m, m->bv), c->da1, C, D, D);

    /* 第 11 步：LN1 反向，把 da1 的梯度送回 xe */
    memset(c->dxe, 0, sizeof(float) * (size_t)C * D);      /* dL/dxe 先清零 */
    ln_backward(c->da1, c->xe, m->lng1, grad_of(m, m->lng1), grad_of(m, m->lnb1),
                mu1, iv1, c->dxe, C, D);
    for (size_t k = 0; k < (size_t)C * (size_t)D; ++k) c->dxe[k] += c->dx1[k]; /* 再补上残差 1 直通 xe 的那一路 */

    /* 第 12 步：把梯度写回"字符嵌入表"和"位置嵌入表"。
     * 嵌入层是查表操作，所以它的梯度是散点累加：同一个字符在上下文里出现两次就叠加两次。*/
    float *gE = grad_of(m, m->E);                          /* 字符嵌入的梯度（V×D）*/
    float *gP = grad_of(m, m->P);                          /* 位置嵌入的梯度（C×D）*/
    for (int i = 0; i < C; ++i) {                          /* 逐个位置 */
        int id = c->ctx[i];                                /* 该位置上的字符 id */
        if (id < 0) id = 0;                                /* 越界保护：过小夹到 0 */
        if (id >= V) id = V - 1;                           /* 越界保护：过大夹到 V-1 */
        float       *ge  = gE + (size_t)id * (size_t)D;    /* 这个字符嵌入向量的梯度首地址 */
        float       *gp  = gP + (size_t)i * (size_t)D;     /* 这个位置嵌入向量的梯度首地址 */
        const float *dxs = c->dxe + (size_t)i * (size_t)D; /* 本位置算出来的输入梯度 */
        for (int d = 0; d < D; ++d) {                      /* 逐维累加 */
            ge[d] += dxs[d];                               /* 字符嵌入：同一字符出现多次会叠加 */
            gp[d] += dxs[d];                               /* 位置嵌入：每个位置只出现一次 */
        }
    }

    return loss;                                           /* 返回本样本的损失，训练循环负责取平均 */
}

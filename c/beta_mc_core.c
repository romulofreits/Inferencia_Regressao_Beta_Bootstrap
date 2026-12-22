/* ==========================================================================
   beta_mc_core.c

   Núcleo em C (ligado ao R via .Call) da simulação de Monte Carlo com
   réplicas bootstrap para os testes LR/Wald/Score em regressão beta com
   dispersão variável (ligação logit/log), portado de
   simulacao_mc_beta_mod_20260710-1.R.

   - Otimização via vmmin (BFGS) com fallback nmmin (Nelder-Mead), as
     mesmas rotinas que o optim() do R usa internamente (R_ext/Applic.h).
   - digamma/trigamma/dbeta vêm de Rmath.h.
   - Geração aleatória usa um PRNG próprio (xoshiro256**): rbeta() do R usa
     o RNG global do R, e vmmin/nmmin usam o alocador de memória do R
     internamente — nenhum dos dois é seguro para chamar de múltiplas
     threads simultâneas (testado e confirmado: causa segfault sob
     OpenMP). Por isso este arquivo processa as réplicas de Monte Carlo
     SEMPRE em série; o paralelismo entre réplicas é feito no nível do R,
     via future_lapply (processos separados, sem esse problema), com cada
     processo chamando C_simula_mc uma vez para cobrir um bloco de
     réplicas rapidamente em C.
   ========================================================================== */

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Applic.h>   /* vmmin, nmmin */
#include <Rmath.h>          /* digamma, trigamma, dbeta */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

#define MAXPAR 16

/* ==========================================================================
   1. PRNG thread-safe (xoshiro256**) + amostrador Beta (via 2 Gamma)
   ========================================================================== */

typedef struct { uint64_t s[4]; } rng_state_t;

static uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64_next(uint64_t *seed) {
    uint64_t z = (*seed += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_state_t *st, uint64_t seed) {
    uint64_t sm = seed;
    st->s[0] = splitmix64_next(&sm);
    st->s[1] = splitmix64_next(&sm);
    st->s[2] = splitmix64_next(&sm);
    st->s[3] = splitmix64_next(&sm);
}

static uint64_t xoshiro_next(rng_state_t *st) {
    uint64_t *s = st->s;
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

/* uniforme em (0,1), 53 bits de precisão */
static double rng_unif(rng_state_t *st) {
    double u = (xoshiro_next(st) >> 11) * (1.0 / 9007199254740992.0);
    if (u <= 0.0) u = 1e-300;
    if (u >= 1.0) u = 1.0 - 1e-16;
    return u;
}

/* Gamma(shape,1) via Marsaglia & Tsang (2000), shape > 0 */
static double rng_gamma1(rng_state_t *st, double shape) {
    if (shape < 1.0) {
        double u = rng_unif(st);
        return rng_gamma1(st, shape + 1.0) * pow(u, 1.0 / shape);
    }
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v, u1, u2;
        do {
            u1 = rng_unif(st);
            u2 = rng_unif(st);
            x = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        double u = rng_unif(st);
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
        if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) return d * v;
    }
}

static double rng_rbeta(rng_state_t *st, double a, double b) {
    double ga = rng_gamma1(st, a);
    double gb = rng_gamma1(st, b);
    return ga / (ga + gb);
}

/* ==========================================================================
   2. Modelo beta: log-verossimilhança, escore, Fisher
   ========================================================================== */

typedef struct {
    const double *y;
    const double *mX; /* n x p, column-major */
    const double *mZ; /* n x q, column-major */
    int n, p, q;
} ModelData;

static double neg_loglik(int npar, double *theta, void *ex) {
    ModelData *md = (ModelData *)ex;
    int n = md->n, p = md->p, q = md->q;
    double ll = 0.0;
    for (int i = 0; i < n; i++) {
        double eta1 = 0.0, eta2 = 0.0;
        for (int j = 0; j < p; j++) eta1 += md->mX[i + j * n] * theta[j];
        for (int j = 0; j < q; j++) eta2 += md->mZ[i + j * n] * theta[p + j];
        double mu  = 1.0 / (1.0 + exp(-eta1));
        double phi = exp(eta2);
        double a = mu * phi, b = (1.0 - mu) * phi;
        if (!(a >= 1e-6) || !(b >= 1e-6) || !isfinite(a) || !isfinite(b))
            return 1e15;
        double dens = dbeta(md->y[i], a, b, 1);
        if (!isfinite(dens)) return 1e15;
        ll += dens;
    }
    if (!isfinite(ll)) return 1e15;
    return -ll;
}

static void neg_score(int npar, double *theta, double *gr, void *ex) {
    ModelData *md = (ModelData *)ex;
    int n = md->n, p = md->p, q = md->q;
    for (int j = 0; j < npar; j++) gr[j] = 0.0;
    for (int i = 0; i < n; i++) {
        double eta1 = 0.0, eta2 = 0.0;
        for (int j = 0; j < p; j++) eta1 += md->mX[i + j * n] * theta[j];
        for (int j = 0; j < q; j++) eta2 += md->mZ[i + j * n] * theta[p + j];
        double mu  = 1.0 / (1.0 + exp(-eta1));
        double phi = exp(eta2);
        double y = md->y[i];
        double ystar = log(y / (1.0 - y));
        double ydag  = log(1.0 - y);
        double mustar = digamma(mu * phi) - digamma((1.0 - mu) * phi);
        double mu_dag = digamma((1.0 - mu) * phi) - digamma(phi);
        double dmu_deta = mu * (1.0 - mu);
        double res_mu = ystar - mustar;
        double w_beta = phi * dmu_deta * res_mu;
        double res_phi = mu * res_mu + (ydag - mu_dag);
        double w_gamma = phi * res_phi;
        for (int j = 0; j < p; j++) gr[j] += md->mX[i + j * n] * w_beta;
        for (int j = 0; j < q; j++) gr[p + j] += md->mZ[i + j * n] * w_gamma;
    }
    for (int j = 0; j < npar; j++) gr[j] = -gr[j];
}

/* score analítico "puro" (sem negação), usado no teste Score */
static void score_beta(const ModelData *md, const double *theta, double *U) {
    neg_score(md->p + md->q, (double *)theta, U, (void *)md);
    for (int j = 0; j < md->p + md->q; j++) U[j] = -U[j];
}

/* Matriz de informação de Fisher esperada, K é (p+q)x(p+q), row-major
   (simétrica, então row-major == column-major). Não depende de y. */
static void fisher_matrix(const ModelData *md, const double *theta, double *K) {
    int n = md->n, p = md->p, q = md->q, k = p + q;
    memset(K, 0, sizeof(double) * (size_t)k * (size_t)k);
    for (int i = 0; i < n; i++) {
        double eta1 = 0.0, eta2 = 0.0;
        for (int j = 0; j < p; j++) eta1 += md->mX[i + j * n] * theta[j];
        for (int j = 0; j < q; j++) eta2 += md->mZ[i + j * n] * theta[p + j];
        double mu  = 1.0 / (1.0 + exp(-eta1));
        double phi = exp(eta2);
        double Vstar = trigamma(mu * phi) + trigamma((1.0 - mu) * phi);
        double Vdag  = trigamma((1.0 - mu) * phi) - trigamma(phi);
        double Cvec  = -trigamma((1.0 - mu) * phi);
        double dmu = mu * (1.0 - mu);
        double wbb = phi * phi * dmu * dmu * Vstar;
        double wbg = phi * phi * dmu * (mu * Vstar + Cvec);
        double wgg = phi * phi * (mu * mu * Vstar + 2.0 * mu * Cvec + Vdag);
        for (int a = 0; a < p; a++) {
            double xa = md->mX[i + a * n];
            for (int b = 0; b < p; b++)
                K[a * k + b] += xa * wbb * md->mX[i + b * n];
            for (int b = 0; b < q; b++) {
                double val = xa * wbg * md->mZ[i + b * n];
                K[a * k + (p + b)] += val;
                K[(p + b) * k + a] += val;
            }
        }
        for (int a = 0; a < q; a++) {
            double za = md->mZ[i + a * n];
            for (int b = 0; b < q; b++)
                K[(p + a) * k + (p + b)] += za * wgg * md->mZ[i + b * n];
        }
    }
}

/* ==========================================================================
   3. Álgebra linear pequena: inversão Gauss-Jordan com pivô parcial
   ========================================================================== */

/* Inverte A (k x k, row-major) em lugar. Retorna 0 em sucesso, 1 se singular.
   Usa buffer 'aug' fornecido pelo chamador (tamanho >= k*2*k), evitando
   alocação dinâmica dentro de regiões paralelas. */
static int gauss_jordan_inverse(double *A, int k, double *aug) {
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) aug[i * 2 * k + j] = A[i * k + j];
        for (int j = 0; j < k; j++) aug[i * 2 * k + k + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int i = 0; i < k; i++) {
        int piv = i;
        double best = fabs(aug[i * 2 * k + i]);
        for (int l = i + 1; l < k; l++) {
            double v = fabs(aug[l * 2 * k + i]);
            if (v > best) { best = v; piv = l; }
        }
        if (best < 1e-12) return 1;
        if (piv != i) {
            for (int j = 0; j < 2 * k; j++) {
                double tmp = aug[i * 2 * k + j];
                aug[i * 2 * k + j] = aug[piv * 2 * k + j];
                aug[piv * 2 * k + j] = tmp;
            }
        }
        double pivval = aug[i * 2 * k + i];
        for (int j = 0; j < 2 * k; j++) aug[i * 2 * k + j] /= pivval;
        for (int l = 0; l < k; l++) {
            if (l == i) continue;
            double factor = aug[l * 2 * k + i];
            if (factor == 0.0) continue;
            for (int j = 0; j < 2 * k; j++)
                aug[l * 2 * k + j] -= factor * aug[i * 2 * k + j];
        }
    }
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            A[i * k + j] = aug[i * 2 * k + k + j];
    return 0;
}

static void ols_fit(const double *X, const double *y, int n, int p,
                     double *beta_out, double *scratch_aug /* p*2*p */) {
    double XtX[MAXPAR * MAXPAR];
    double Xty[MAXPAR];
    for (int a = 0; a < p; a++) {
        Xty[a] = 0.0;
        for (int b = 0; b < p; b++) XtX[a * p + b] = 0.0;
    }
    for (int i = 0; i < n; i++) {
        for (int a = 0; a < p; a++) {
            double xa = X[i + a * n];
            Xty[a] += xa * y[i];
            for (int b = 0; b < p; b++)
                XtX[a * p + b] += xa * X[i + b * n];
        }
    }
    if (gauss_jordan_inverse(XtX, p, scratch_aug) != 0) {
        for (int a = 0; a < p; a++) beta_out[a] = 0.0;
        return;
    }
    for (int a = 0; a < p; a++) {
        double s = 0.0;
        for (int b = 0; b < p; b++) s += XtX[a * p + b] * Xty[b];
        beta_out[a] = s;
    }
}

/* ==========================================================================
   4. Estimação por máxima verossimilhança (BFGS via vmmin, fallback NM)
   ========================================================================== */

typedef struct {
    double loglik;
    int conv;
    double theta[MAXPAR];
} FitOut;

static void fit_model(const ModelData *md, FitOut *out) {
    int p = md->p, q = md->q, npar = p + q;
    double start[MAXPAR];
    double aug_scratch[MAXPAR * 2 * MAXPAR];

    double *eta0 = (double *)malloc(sizeof(double) * (size_t)md->n);
    for (int i = 0; i < md->n; i++) {
        double yi = md->y[i];
        if (yi < 1e-4) yi = 1e-4;
        if (yi > 1.0 - 1e-4) yi = 1.0 - 1e-4;
        eta0[i] = log(yi / (1.0 - yi));
    }
    double b_init[MAXPAR];
    ols_fit(md->mX, eta0, md->n, p, b_init, aug_scratch);
    free(eta0);

    for (int j = 0; j < p; j++) start[j] = b_init[j];
    start[p] = log(10.0);
    for (int j = 1; j < q; j++) start[p + j] = 0.0;

    double b[MAXPAR];
    memcpy(b, start, sizeof(double) * (size_t)npar);
    int mask[MAXPAR];
    for (int j = 0; j < npar; j++) mask[j] = 1;
    double Fmin;
    int fncount = 0, grcount = 0, fail = 0;

    vmmin(npar, b, &Fmin, neg_loglik, neg_score, 500, 0, mask,
          -1e300, 1e-10, 10, (void *)md, &fncount, &grcount, &fail);

    if (fail != 0) {
        double bstart[MAXPAR], bout[MAXPAR];
        memcpy(bstart, start, sizeof(double) * (size_t)npar);
        int fail2 = 0, fncount2 = 0;
        nmmin(npar, bstart, bout, &Fmin, neg_loglik, &fail2,
              -1e300, 1e-10, (void *)md, 1.0, 0.5, 2.0, 0, &fncount2, 3000);
        memcpy(b, bout, sizeof(double) * (size_t)npar);
        fail = fail2;
    }

    out->conv = fail;
    out->loglik = -Fmin;
    memcpy(out->theta, b, sizeof(double) * (size_t)npar);
}

static void drop_column(const double *X, int n, int p, int colidx0, double *Xr) {
    int newcol = 0;
    for (int j = 0; j < p; j++) {
        if (j == colidx0) continue;
        memcpy(&Xr[(size_t)newcol * n], &X[(size_t)j * n], sizeof(double) * (size_t)n);
        newcol++;
    }
}

/* ==========================================================================
   5. Estatísticas de teste (LR, Wald, Score)
   ========================================================================== */

typedef struct {
    double LR, W, SR;
    double theta_hat[MAXPAR];
    double theta_tilde[MAXPAR]; /* comprimento total, com 0 na posição restrita */
    int ok;
} TestResult;

/* scratch: buffers reutilizáveis fornecidos pelo chamador para evitar
   malloc/free repetido dentro do laço de bootstrap (custo real em B=1000) */
typedef struct {
    double *mXr;          /* n x (p-1) */
    double aug[MAXPAR * 2 * MAXPAR];
} TestScratch;

static void calcula_testes_c(const double *y, const ModelData *mdFull,
                              int colRestrita0, TestScratch *sc, TestResult *tr) {
    tr->ok = 0;
    int n = mdFull->n, p = mdFull->p, q = mdFull->q, npar = p + q;

    ModelData md_u = *mdFull;
    md_u.y = y;
    FitOut fit_i;
    fit_model(&md_u, &fit_i);

    drop_column(mdFull->mX, n, p, colRestrita0, sc->mXr);
    ModelData md_r;
    md_r.y = y; md_r.mX = sc->mXr; md_r.mZ = mdFull->mZ;
    md_r.n = n; md_r.p = p - 1; md_r.q = q;
    FitOut fit_r;
    fit_model(&md_r, &fit_r);

    if (fit_i.conv != 0 || fit_r.conv != 0) return;

    double theta_tilde_full[MAXPAR];
    { int idx = 0;
      for (int j = 0; j < npar; j++) {
          if (j == colRestrita0) theta_tilde_full[j] = 0.0;
          else { theta_tilde_full[j] = fit_r.theta[idx]; idx++; }
      }
    }

    double LR = 2.0 * (fit_i.loglik - fit_r.loglik);
    if (LR < 0.0) LR = 0.0;

    double K_hat[MAXPAR * MAXPAR];
    fisher_matrix(mdFull, fit_i.theta, K_hat);
    if (gauss_jordan_inverse(K_hat, npar, sc->aug) != 0) return;
    double Kww_inv = K_hat[colRestrita0 * npar + colRestrita0];
    if (!(Kww_inv > 0.0) || !isfinite(Kww_inv)) return;
    double W = (fit_i.theta[colRestrita0] * fit_i.theta[colRestrita0]) / Kww_inv;

    ModelData md_full_y = *mdFull;
    md_full_y.y = y;
    double U_tilde[MAXPAR];
    score_beta(&md_full_y, theta_tilde_full, U_tilde);

    double K_tilde[MAXPAR * MAXPAR];
    fisher_matrix(mdFull, theta_tilde_full, K_tilde);
    if (gauss_jordan_inverse(K_tilde, npar, sc->aug) != 0) return;
    double Komm = K_tilde[colRestrita0 * npar + colRestrita0];
    double SR = U_tilde[colRestrita0] * U_tilde[colRestrita0] * Komm;

    tr->LR = LR; tr->W = W; tr->SR = SR;
    memcpy(tr->theta_hat, fit_i.theta, sizeof(double) * (size_t)npar);
    memcpy(tr->theta_tilde, theta_tilde_full, sizeof(double) * (size_t)npar);
    tr->ok = 1;
}

static double pval_boot(double tau_obs, const double *tau_boot, int nboot) {
    int n = 0;
    int cnt = 0;
    for (int i = 0; i < nboot; i++) {
        if (isfinite(tau_boot[i])) {
            n++;
            if (tau_boot[i] >= tau_obs) cnt++;
        }
    }
    if (n == 0) return NA_REAL;
    return (1.0 + cnt) / (n + 1.0);
}

/* ==========================================================================
   6. Bootstrap paramétrico sob H0 + uma réplica de Monte Carlo
   ========================================================================== */

/* Executa uma réplica completa de MC: gera y, calcula estatísticas
   observadas, ajusta o modelo restrito, roda B bootstraps, e preenche a
   matriz de rejeição 6 x n_alpha (linhas: LR,W,SR,LR*,W*,SR*).
   Retorna 1 se a réplica é válida (deve ser contabilizada), 0 caso
   contrário. Todo o trabalho aqui usa apenas malloc/free e o RNG próprio —
   nada de API do R — para ser seguro dentro da região paralela OpenMP. */
static int uma_replica_c(rng_state_t *rng,
                          const double *a_true, const double *b_true,
                          const ModelData *mdFull, int colRestrita0,
                          int B, const double *alpha_vec, int n_alpha,
                          const double *crit_chisq,
                          double *rej /* 6 x n_alpha, row-major */) {
    int n = mdFull->n, p = mdFull->p;

    double *y = (double *)malloc(sizeof(double) * (size_t)n);
    for (int i = 0; i < n; i++) {
        double yi = rng_rbeta(rng, a_true[i], b_true[i]);
        if (yi < 1e-8) yi = 1e-8;
        if (yi > 1.0 - 1e-8) yi = 1.0 - 1e-8;
        y[i] = yi;
    }

    TestScratch sc;
    sc.mXr = (double *)malloc(sizeof(double) * (size_t)n * (size_t)(p - 1));

    TestResult obs;
    calcula_testes_c(y, mdFull, colRestrita0, &sc, &obs);
    if (!obs.ok) { free(y); free(sc.mXr); return 0; }

    /* DGP nulo do bootstrap: usa o ajuste restrito já obtido em 'obs'
       (evita reajustar o modelo restrito uma segunda vez, como fazia o R) */
    double *a_b = (double *)malloc(sizeof(double) * (size_t)n);
    double *b_b = (double *)malloc(sizeof(double) * (size_t)n);
    for (int i = 0; i < n; i++) {
        double eta1 = 0.0, eta2 = 0.0;
        for (int j = 0; j < mdFull->p; j++) eta1 += mdFull->mX[i + j * n] * obs.theta_tilde[j];
        for (int j = 0; j < mdFull->q; j++) eta2 += mdFull->mZ[i + j * n] * obs.theta_tilde[mdFull->p + j];
        double mu  = 1.0 / (1.0 + exp(-eta1));
        double phi = exp(eta2);
        a_b[i] = mu * phi;
        b_b[i] = (1.0 - mu) * phi;
    }

    double *LRb = (double *)malloc(sizeof(double) * (size_t)B);
    double *Wb  = (double *)malloc(sizeof(double) * (size_t)B);
    double *SRb = (double *)malloc(sizeof(double) * (size_t)B);

    double *yb = (double *)malloc(sizeof(double) * (size_t)n);
    for (int bb = 0; bb < B; bb++) {
        for (int i = 0; i < n; i++) {
            double yi = rng_rbeta(rng, a_b[i], b_b[i]);
            if (yi < 1e-8) yi = 1e-8;
            if (yi > 1.0 - 1e-8) yi = 1.0 - 1e-8;
            yb[i] = yi;
        }
        TestResult tb;
        calcula_testes_c(yb, mdFull, colRestrita0, &sc, &tb);
        if (tb.ok) { LRb[bb] = tb.LR; Wb[bb] = tb.W; SRb[bb] = tb.SR; }
        else       { LRb[bb] = NA_REAL; Wb[bb] = NA_REAL; SRb[bb] = NA_REAL; }
    }
    free(yb);
    free(a_b); free(b_b);
    free(y); free(sc.mXr);

    /* rej eh 6 x n_alpha, column-major (mesmo layout de matriz do R):
       elemento (linha, coluna) fica no indice linha + coluna*6 */
    memset(rej, 0, sizeof(double) * 6 * (size_t)n_alpha);
    for (int j = 0; j < n_alpha; j++) {
        double alv = alpha_vec[j];
        rej[0 + j * 6] = (obs.LR > crit_chisq[j]) ? 1.0 : 0.0;
        rej[1 + j * 6] = (obs.W  > crit_chisq[j]) ? 1.0 : 0.0;
        rej[2 + j * 6] = (obs.SR > crit_chisq[j]) ? 1.0 : 0.0;

        int nLR = 0, nW = 0, nSR = 0;
        for (int bb = 0; bb < B; bb++) {
            if (isfinite(LRb[bb])) nLR++;
            if (isfinite(Wb[bb]))  nW++;
            if (isfinite(SRb[bb])) nSR++;
        }
        if (nLR >= 5) {
            double p_ = pval_boot(obs.LR, LRb, B);
            rej[3 + j * 6] = (isfinite(p_) && p_ < alv) ? 1.0 : 0.0;
        }
        if (nW >= 5) {
            double p_ = pval_boot(obs.W, Wb, B);
            rej[4 + j * 6] = (isfinite(p_) && p_ < alv) ? 1.0 : 0.0;
        }
        if (nSR >= 5) {
            double p_ = pval_boot(obs.SR, SRb, B);
            rej[5 + j * 6] = (isfinite(p_) && p_ < alv) ? 1.0 : 0.0;
        }
    }
    free(LRb); free(Wb); free(SRb);
    return 1;
}

/* ==========================================================================
   7. Ponto de entrada .Call
   ========================================================================== */

SEXP C_simula_mc(SEXP mX_, SEXP mZ_, SEXP a_true_, SEXP b_true_,
                  SEXP colRestrita_, SEXP alphaVec_, SEXP critChisq_,
                  SEXP Rreps_, SEXP Bboot_, SEXP seed_) {
    int n = Rf_nrows(mX_);
    int p = Rf_ncols(mX_);
    int q = Rf_ncols(mZ_);
    int npar = p + q;
    if (npar > MAXPAR)
        Rf_error("numero de parametros (%d) excede MAXPAR (%d)", npar, MAXPAR);
    if (LENGTH(alphaVec_) > 64)
        Rf_error("alpha_vec tem mais de 64 elementos (limite do buffer interno)");

    const double *mX = REAL(mX_);
    const double *mZ = REAL(mZ_);
    const double *a_true = REAL(a_true_);
    const double *b_true = REAL(b_true_);
    int colRestrita0 = Rf_asInteger(colRestrita_) - 1; /* R eh 1-based */
    const double *alpha_vec = REAL(alphaVec_);
    int n_alpha = LENGTH(alphaVec_);
    const double *crit_chisq = REAL(critChisq_);
    int Rreps = Rf_asInteger(Rreps_);
    int Bboot = Rf_asInteger(Bboot_);
    double master_seed = Rf_asReal(seed_);

    ModelData mdFull;
    mdFull.y = NULL; mdFull.mX = mX; mdFull.mZ = mZ;
    mdFull.n = n; mdFull.p = p; mdFull.q = q;

    /* IMPORTANTE: este laco eh sempre SERIAL (nao usa OpenMP), mesmo em
       builds com _OPENMP. vmmin/nmmin (R_ext/Applic.h) usam o alocador de
       memoria do R internamente, que nao eh thread-safe — chama-los de
       threads OpenMP corrompe a heap e causa segfault (confirmado em teste).
       O paralelismo entre replicas fica por conta do R (future_lapply),
       que usa processos separados: cada processo tem sua propria copia
       do R, entao vmmin/nmmin nunca sao chamados concorrentemente dentro
       do MESMO processo. Esta funcao processa 'Rreps' replicas em serie,
       rapido o bastante (por ser C, nao R) para que cada chamada feita
       por um worker do future_lapply cubra um bloco de replicas. */
    double *rejAccum = (double *)malloc(sizeof(double) * 6 * (size_t)n_alpha);
    memset(rejAccum, 0, sizeof(double) * 6 * (size_t)n_alpha);
    int n_valid = 0;

    for (int r = 0; r < Rreps; r++) {
        rng_state_t rng;
        uint64_t seed_r = (uint64_t)master_seed * 0x9E3779B97F4A7C15ULL
                           + (uint64_t)(r + 1) * 0xBF58476D1CE4E5B9ULL;
        rng_seed(&rng, seed_r);

        double rej[6 * 64]; /* n_alpha assumido <= 64, checado abaixo */
        int ok = uma_replica_c(&rng, a_true, b_true, &mdFull, colRestrita0,
                                Bboot, alpha_vec, n_alpha, crit_chisq, rej);
        if (ok) {
            for (int idx = 0; idx < 6 * n_alpha; idx++) rejAccum[idx] += rej[idx];
            n_valid += 1;
        }
        R_CheckUserInterrupt();
    }

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP rejSexp = PROTECT(Rf_allocMatrix(REALSXP, 6, n_alpha));
    double *rejOut = REAL(rejSexp);
    memcpy(rejOut, rejAccum, sizeof(double) * 6 * (size_t)n_alpha);
    free(rejAccum);
    SEXP nvalidSexp = PROTECT(Rf_ScalarInteger(n_valid));
    SET_VECTOR_ELT(result, 0, rejSexp);
    SET_VECTOR_ELT(result, 1, nvalidSexp);

    SEXP names = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_STRING_ELT(names, 0, Rf_mkChar("rej"));
    SET_STRING_ELT(names, 1, Rf_mkChar("n_valid"));
    Rf_setAttrib(result, R_NamesSymbol, names);

    UNPROTECT(4);
    return result;
}

/* ==========================================================================
   8. Wrappers .Call auxiliares (usados só para validar C contra R)
   ========================================================================== */

SEXP C_loglik_test(SEXP theta_, SEXP y_, SEXP mX_, SEXP mZ_) {
    int n = Rf_nrows(mX_), p = Rf_ncols(mX_), q = Rf_ncols(mZ_);
    ModelData md; md.y = REAL(y_); md.mX = REAL(mX_); md.mZ = REAL(mZ_);
    md.n = n; md.p = p; md.q = q;
    double negll = neg_loglik(p + q, REAL(theta_), &md);
    return Rf_ScalarReal(-negll);
}

SEXP C_score_test(SEXP theta_, SEXP y_, SEXP mX_, SEXP mZ_) {
    int n = Rf_nrows(mX_), p = Rf_ncols(mX_), q = Rf_ncols(mZ_);
    ModelData md; md.y = REAL(y_); md.mX = REAL(mX_); md.mZ = REAL(mZ_);
    md.n = n; md.p = p; md.q = q;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, p + q));
    score_beta(&md, REAL(theta_), REAL(out));
    UNPROTECT(1);
    return out;
}

SEXP C_fisher_test(SEXP theta_, SEXP mX_, SEXP mZ_) {
    int n = Rf_nrows(mX_), p = Rf_ncols(mX_), q = Rf_ncols(mZ_);
    ModelData md; md.y = NULL; md.mX = REAL(mX_); md.mZ = REAL(mZ_);
    md.n = n; md.p = p; md.q = q;
    int k = p + q;
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, k, k));
    double *Krow = (double *)malloc(sizeof(double) * (size_t)k * (size_t)k);
    fisher_matrix(&md, REAL(theta_), Krow);
    double *Kout = REAL(out);
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            Kout[i + j * k] = Krow[i * k + j]; /* K eh simetrica: row-major == col-major */
    free(Krow);
    UNPROTECT(1);
    return out;
}

SEXP C_fit_test(SEXP y_, SEXP mX_, SEXP mZ_) {
    int n = Rf_nrows(mX_), p = Rf_ncols(mX_), q = Rf_ncols(mZ_);
    ModelData md; md.y = REAL(y_); md.mX = REAL(mX_); md.mZ = REAL(mZ_);
    md.n = n; md.p = p; md.q = q;
    FitOut fit;
    fit_model(&md, &fit);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
    SEXP theta = PROTECT(Rf_allocVector(REALSXP, p + q));
    memcpy(REAL(theta), fit.theta, sizeof(double) * (size_t)(p + q));
    SET_VECTOR_ELT(out, 0, theta);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(fit.loglik));
    SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(fit.conv));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 3));
    SET_STRING_ELT(names, 0, Rf_mkChar("theta"));
    SET_STRING_ELT(names, 1, Rf_mkChar("loglik"));
    SET_STRING_ELT(names, 2, Rf_mkChar("conv"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(3);
    return out;
}

SEXP C_testes_test(SEXP y_, SEXP mX_, SEXP mZ_, SEXP colRestrita_) {
    int n = Rf_nrows(mX_), p = Rf_ncols(mX_), q = Rf_ncols(mZ_);
    ModelData md; md.y = NULL; md.mX = REAL(mX_); md.mZ = REAL(mZ_);
    md.n = n; md.p = p; md.q = q;
    int colRestrita0 = Rf_asInteger(colRestrita_) - 1;

    TestScratch sc;
    sc.mXr = (double *)malloc(sizeof(double) * (size_t)n * (size_t)(p - 1));
    TestResult tr;
    calcula_testes_c(REAL(y_), &md, colRestrita0, &sc, &tr);
    free(sc.mXr);

    SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal(tr.ok ? tr.LR : NA_REAL));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(tr.ok ? tr.W  : NA_REAL));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(tr.ok ? tr.SR : NA_REAL));
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(tr.ok));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 4));
    SET_STRING_ELT(names, 0, Rf_mkChar("LR"));
    SET_STRING_ELT(names, 1, Rf_mkChar("W"));
    SET_STRING_ELT(names, 2, Rf_mkChar("SR"));
    SET_STRING_ELT(names, 3, Rf_mkChar("ok"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(2);
    return out;
}

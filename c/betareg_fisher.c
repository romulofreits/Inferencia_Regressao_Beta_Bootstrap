/* =============================================================================
 *  betareg_fisher.c
 *
 *  Implementacao em C (via .Call) do nucleo de estimacao (Fisher scoring) e
 *  do laco de bootstrap parametrico para o teste LR/W/SR em regressao beta,
 *
 *  Compilar:
 *    R CMD SHLIB betareg_fisher.c
 * =============================================================================
 */

#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <string.h>
#include <math.h>

#define MXEL(M,i,j,n) (M[(i) + (j)*(n)])   /* acesso coluna-major: M[i,j], M tem n linhas */

static const double A_MIN   = 1e-6;
static const double LL_FAIL = -1e15;
static const int    MAXIT_FS   = 100;
static const int    MAXHALF    = 25;
static const double TOL_LL     = 1e-9;

/* --------------------------------------------------------------------------
 * Algebra linear: inversao de matriz p x p (linha-major) via Gauss-Jordan
 * com pivotamento parcial. Retorna 0 em sucesso, -1 se singular.
 * -------------------------------------------------------------------------- */
static int invert_matrix(const double *A, int p, double *Ainv) {
    if (p <= 0) return -1;
    double *M = (double *) R_Calloc((size_t)p * 2 * p, double);
    /* monta [A | I] em formato linha-major, largura 2p */
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++)
            M[i * 2 * p + j] = A[i * p + j];
        for (int j = 0; j < p; j++)
            M[i * 2 * p + p + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int col = 0; col < p; col++) {
        /* pivotamento parcial */
        int piv = col;
        double best = fabs(M[col * 2 * p + col]);
        for (int r = col + 1; r < p; r++) {
            double v = fabs(M[r * 2 * p + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) { R_Free(M); return -1; }
        if (piv != col) {
            for (int j = 0; j < 2 * p; j++) {
                double tmp = M[col * 2 * p + j];
                M[col * 2 * p + j] = M[piv * 2 * p + j];
                M[piv * 2 * p + j] = tmp;
            }
        }
        double pivval = M[col * 2 * p + col];
        for (int j = 0; j < 2 * p; j++) M[col * 2 * p + j] /= pivval;
        for (int r = 0; r < p; r++) {
            if (r == col) continue;
            double factor = M[r * 2 * p + col];
            if (factor == 0.0) continue;
            for (int j = 0; j < 2 * p; j++)
                M[r * 2 * p + j] -= factor * M[col * 2 * p + j];
        }
    }
    for (int i = 0; i < p; i++)
        for (int j = 0; j < p; j++)
            Ainv[i * p + j] = M[i * 2 * p + p + j];
    R_Free(M);
    return 0;
}

/* mat (p x p, linha-major) %*% vec (p) -> out (p) */
static void matvec(const double *Amat, const double *v, int p, double *out) {
    for (int i = 0; i < p; i++) {
        double s = 0.0;
        for (int j = 0; j < p; j++) s += Amat[i * p + j] * v[j];
        out[i] = s;
    }
}

/* --------------------------------------------------------------------------
 * mu = plogis(mX %*% beta), phi = exp(mZ %*% gamma)
 * theta tem comprimento k+q; mX é n x k, mZ é n x q (coluna-major)
 * -------------------------------------------------------------------------- */
static void compute_mu_phi(const double *theta, int k, int q,
                            const double *mX, const double *mZ, int n,
                            double *mu, double *phi) {
    for (int i = 0; i < n; i++) {
        double eta = 0.0;
        for (int j = 0; j < k; j++) eta += MXEL(mX, i, j, n) * theta[j];
        mu[i] = 1.0 / (1.0 + exp(-eta));
        double zeta = 0.0;
        for (int j = 0; j < q; j++) zeta += MXEL(mZ, i, j, n) * theta[k + j];
        phi[i] = exp(zeta);
    }
}

static double loglik_beta_c(const double *y, const double *mu, const double *phi, int n) {
    double ll = 0.0;
    for (int i = 0; i < n; i++) {
        double a = mu[i] * phi[i];
        double b = (1.0 - mu[i]) * phi[i];
        if (a < A_MIN || b < A_MIN) return LL_FAIL;
        double d = dbeta(y[i], a, b, 1);
        if (!R_FINITE(d)) return LL_FAIL;
        ll += d;
    }
    return ll;
}

/* escore: U (k+q) */
static void escore_beta_c(const double *y, const double *mu, const double *phi,
                           const double *mX, const double *mZ, int n, int k, int q,
                           double *U) {
    for (int j = 0; j < k + q; j++) U[j] = 0.0;
    for (int i = 0; i < n; i++) {
        double a = mu[i] * phi[i];
        double b = (1.0 - mu[i]) * phi[i];
        double ystar = log(y[i] / (1.0 - y[i]));
        double ydag  = log(1.0 - y[i]);
        double mustar = digamma(a) - digamma(b);
        double mu_dag = digamma(b) - digamma(phi[i]);
        double dmu_deta = mu[i] * (1.0 - mu[i]);
        double res_mu = ystar - mustar;
        double w_beta = phi[i] * dmu_deta * res_mu;
        double res_phi = mu[i] * res_mu + (ydag - mu_dag);
        double w_gamma = phi[i] * res_phi;
        for (int j = 0; j < k; j++) U[j]     += MXEL(mX, i, j, n) * w_beta;
        for (int j = 0; j < q; j++) U[k + j] += MXEL(mZ, i, j, n) * w_gamma;
    }
}

/* fisher esperado: K ((k+q) x (k+q), linha-major) */
static void fisher_beta_c(const double *mu, const double *phi,
                           const double *mX, const double *mZ, int n, int k, int q,
                           double *K) {
    int p = k + q;
    memset(K, 0, sizeof(double) * (size_t)p * p);
    for (int i = 0; i < n; i++) {
        double a = mu[i] * phi[i];
        double b = (1.0 - mu[i]) * phi[i];
        double Vstar = trigamma(a) + trigamma(b);
        double Vdag  = trigamma(b) - trigamma(phi[i]);
        double Cvec  = -trigamma(b);
        double dmu = mu[i] * (1.0 - mu[i]);
        double wbb = phi[i] * phi[i] * dmu * dmu * Vstar;
        double wbg = phi[i] * phi[i] * dmu * (mu[i] * Vstar + Cvec);
        double wgg = phi[i] * phi[i] * (mu[i] * mu[i] * Vstar + 2.0 * mu[i] * Cvec + Vdag);
        for (int a1 = 0; a1 < k; a1++)
            for (int a2 = 0; a2 < k; a2++)
                K[a1 * p + a2] += MXEL(mX, i, a1, n) * wbb * MXEL(mX, i, a2, n);
        for (int a1 = 0; a1 < k; a1++)
            for (int a2 = 0; a2 < q; a2++) {
                double val = MXEL(mX, i, a1, n) * wbg * MXEL(mZ, i, a2, n);
                K[a1 * p + (k + a2)] += val;
                K[(k + a2) * p + a1] += val;
            }
        for (int a1 = 0; a1 < q; a1++)
            for (int a2 = 0; a2 < q; a2++)
                K[(k + a1) * p + (k + a2)] += MXEL(mZ, i, a1, n) * wgg * MXEL(mZ, i, a2, n);
    }
}

/* OLS simples para valores iniciais de beta: resolve (X'X) b = X'eta0 */
static void ols_init(const double *mX, int n, int k, const double *eta0, double *b) {
    double *XtX = (double *) R_Calloc((size_t)k * k, double);
    double *Xty = (double *) R_Calloc((size_t)k, double);
    memset(XtX, 0, sizeof(double) * (size_t)k * k);
    memset(Xty, 0, sizeof(double) * (size_t)k);
    for (int i = 0; i < n; i++) {
        for (int a1 = 0; a1 < k; a1++) {
            Xty[a1] += MXEL(mX, i, a1, n) * eta0[i];
            for (int a2 = 0; a2 < k; a2++)
                XtX[a1 * k + a2] += MXEL(mX, i, a1, n) * MXEL(mX, i, a2, n);
        }
    }
    double *XtXinv = (double *) R_Calloc((size_t)k * k, double);
    if (invert_matrix(XtX, k, XtXinv) == 0) {
        matvec(XtXinv, Xty, k, b);
    } else {
        for (int j = 0; j < k; j++) b[j] = 0.0;
    }
    R_Free(XtX); R_Free(Xty); R_Free(XtXinv);
}

/* --------------------------------------------------------------------------
 * Fisher scoring com step-halving.
 * theta (tamanho p=k+q) é atualizado in-place. Retorna 0 se convergiu.
 * -------------------------------------------------------------------------- */
static int fisher_scoring(double *theta, int k, int q,
                           const double *y, const double *mX, const double *mZ, int n,
                           double *loglik_out) {
    int p = k + q;
    double *mu = (double *) R_Calloc((size_t)n, double);
    double *phi = (double *) R_Calloc((size_t)n, double);
    double *U = (double *) R_Calloc((size_t)p, double);
    double *K = (double *) R_Calloc((size_t)p * p, double);
    double *Kinv = (double *) R_Calloc((size_t)p * p, double);
    double *delta = (double *) R_Calloc((size_t)p, double);
    double *theta_try = (double *) R_Calloc((size_t)p, double);

    compute_mu_phi(theta, k, q, mX, mZ, n, mu, phi);
    double ll = loglik_beta_c(y, mu, phi, n);
    int conv = 1; /* 1 = falhou, 0 = ok */

    if (ll <= LL_FAIL / 2) { conv = 1; goto fim; }

    for (int it = 0; it < MAXIT_FS; it++) {
        escore_beta_c(y, mu, phi, mX, mZ, n, k, q, U);
        fisher_beta_c(mu, phi, mX, mZ, n, k, q, K);
        if (invert_matrix(K, p, Kinv) != 0) { conv = 1; goto fim; }
        matvec(Kinv, U, p, delta);

        double ll_try = LL_FAIL;
        int accepted = 0;
        double step = 1.0;
        for (int h = 0; h <= MAXHALF; h++) {
            for (int j = 0; j < p; j++) theta_try[j] = theta[j] + step * delta[j];
            compute_mu_phi(theta_try, k, q, mX, mZ, n, mu, phi);
            ll_try = loglik_beta_c(y, mu, phi, n);
            if (ll_try > ll - 1e-10) { accepted = 1; break; }
            step *= 0.5;
        }
        if (!accepted) { conv = 1; goto fim; }

        double diff = fabs(ll_try - ll);
        memcpy(theta, theta_try, sizeof(double) * (size_t)p);
        ll = ll_try;
        if (diff < TOL_LL) { conv = 0; break; }
        if (it == MAXIT_FS - 1) conv = 1;
    }

fim:
    *loglik_out = ll;
    R_Free(mu); R_Free(phi); R_Free(U); R_Free(K);
    R_Free(Kinv); R_Free(delta); R_Free(theta_try);
    return conv;
}

/* --------------------------------------------------------------------------
 * Ajuste irrestrito: theta (k+q), retorna conv (0=ok) e loglik
 * -------------------------------------------------------------------------- */
static int fit_unrestricted(const double *y, const double *mX, const double *mZ,
                             int n, int k, int q, double *theta, double *loglik) {
    double *eta0 = (double *) R_Calloc((size_t)n, double);
    for (int i = 0; i < n; i++) {
        double yy = y[i];
        if (yy < 1e-4) yy = 1e-4;
        if (yy > 1 - 1e-4) yy = 1 - 1e-4;
        eta0[i] = log(yy / (1.0 - yy));
    }
    ols_init(mX, n, k, eta0, theta);         /* theta[0..k-1] */
    theta[k] = log(10.0);
    for (int j = 1; j < q; j++) theta[k + j] = 0.0;
    R_Free(eta0);
    return fisher_scoring(theta, k, q, y, mX, mZ, n, loglik);
}

/* --------------------------------------------------------------------------
 * Ajuste restrito: remove a coluna (0-indexed) col0 de mX; devolve theta
 * completo (comprimento k+q) com 0 na posicao col0.
 * -------------------------------------------------------------------------- */
static int fit_restricted(const double *y, const double *mX, const double *mZ,
                           int n, int k, int q, int col0,
                           double *theta_full, double *loglik) {
    int kr = k - 1;
    double *mXr = (double *) R_Calloc((size_t)n * kr, double);
    int jj = 0;
    for (int j = 0; j < k; j++) {
        if (j == col0) continue;
        for (int i = 0; i < n; i++) MXEL(mXr, i, jj, n) = MXEL(mX, i, j, n);
        jj++;
    }
    double *eta0 = (double *) R_Calloc((size_t)n, double);
    for (int i = 0; i < n; i++) {
        double yy = y[i];
        if (yy < 1e-4) yy = 1e-4;
        if (yy > 1 - 1e-4) yy = 1 - 1e-4;
        eta0[i] = log(yy / (1.0 - yy));
    }
    double *theta_r = (double *) R_Calloc((size_t)(kr + q), double);
    ols_init(mXr, n, kr, eta0, theta_r);
    theta_r[kr] = log(10.0);
    for (int j = 1; j < q; j++) theta_r[kr + j] = 0.0;

    int conv = fisher_scoring(theta_r, kr, q, y, mXr, mZ, n, loglik);

    /* expande para theta_full (k+q), com 0 em col0 */
    jj = 0;
    for (int j = 0; j < k; j++) {
        if (j == col0) theta_full[j] = 0.0;
        else theta_full[j] = theta_r[jj++];
    }
    for (int j = 0; j < q; j++) theta_full[k + j] = theta_r[kr + j];

    R_Free(mXr); R_Free(eta0); R_Free(theta_r);
    return conv;
}

/* --------------------------------------------------------------------------
 * calcula_testes: ajusta irrestrito e restrito, devolve LR, W, SR e ambos
 * os vetores theta. Retorna 1 se ok, 0 se falhou (mesma semantica do R:
 * NA em caso de falha).
 * -------------------------------------------------------------------------- */
static int calcula_testes_core(const double *y, const double *mX, const double *mZ,
                                int n, int k, int q, int col0,
                                double *LR, double *W, double *SR,
                                double *theta_hat, double *theta_tilde) {
    int p = k + q;
    double ll_hat, ll_tilde;

    int conv_i = fit_unrestricted(y, mX, mZ, n, k, q, theta_hat, &ll_hat);
    if (conv_i != 0) return 0;

    int conv_r = fit_restricted(y, mX, mZ, n, k, q, col0, theta_tilde, &ll_tilde);
    if (conv_r != 0) return 0;

    double lr = 2.0 * (ll_hat - ll_tilde);
    if (lr < 0) lr = 0;
    *LR = lr;

    /* Wald */
    double *mu = (double *) R_Calloc((size_t)n, double);
    double *phi = (double *) R_Calloc((size_t)n, double);
    double *K = (double *) R_Calloc((size_t)p * p, double);
    double *Kinv = (double *) R_Calloc((size_t)p * p, double);

    compute_mu_phi(theta_hat, k, q, mX, mZ, n, mu, phi);
    fisher_beta_c(mu, phi, mX, mZ, n, k, q, K);
    if (invert_matrix(K, p, Kinv) != 0) {
        R_Free(mu); R_Free(phi); R_Free(K); R_Free(Kinv);
        return 0;
    }
    double Kww_inv = Kinv[col0 * p + col0];
    if (!R_FINITE(Kww_inv) || Kww_inv <= 0) {
        R_Free(mu); R_Free(phi); R_Free(K); R_Free(Kinv);
        return 0;
    }
    *W = (theta_hat[col0] * theta_hat[col0]) / Kww_inv;

    /* Score (Rao) */
    double *U_tilde = (double *) R_Calloc((size_t)p, double);
    compute_mu_phi(theta_tilde, k, q, mX, mZ, n, mu, phi);
    escore_beta_c(y, mu, phi, mX, mZ, n, k, q, U_tilde);
    fisher_beta_c(mu, phi, mX, mZ, n, k, q, K);
    if (invert_matrix(K, p, Kinv) != 0) {
        R_Free(mu); R_Free(phi); R_Free(K); R_Free(Kinv); R_Free(U_tilde);
        return 0;
    }
    double Komm = Kinv[col0 * p + col0];
    *SR = U_tilde[col0] * U_tilde[col0] * Komm;

    R_Free(mu); R_Free(phi); R_Free(K); R_Free(Kinv); R_Free(U_tilde);
    return 1;
}

/* --------------------------------------------------------------------------
 * .Call: calcula_testes_C(y, mX, mZ, col_restrita)
 * -------------------------------------------------------------------------- */
SEXP calcula_testes_C(SEXP y_, SEXP mX_, SEXP mZ_, SEXP col_restrita_) {
    int n = LENGTH(y_);
    SEXP dimX = getAttrib(mX_, R_DimSymbol);
    SEXP dimZ = getAttrib(mZ_, R_DimSymbol);
    int k = INTEGER(dimX)[1];
    int q = INTEGER(dimZ)[1];
    int col0 = INTEGER(col_restrita_)[0] - 1; /* R é 1-indexado */

    double *y = REAL(y_), *mX = REAL(mX_), *mZ = REAL(mZ_);
    double LR, W, SR;
    double *theta_hat   = (double *) R_Calloc((size_t)(k + q), double);
    double *theta_tilde = (double *) R_Calloc((size_t)(k + q), double);

    int ok = calcula_testes_core(y, mX, mZ, n, k, q, col0, &LR, &W, &SR, theta_hat, theta_tilde);

    SEXP out = PROTECT(allocVector(VECSXP, 6));
    SEXP nms = PROTECT(allocVector(STRSXP, 6));
    SET_STRING_ELT(nms, 0, mkChar("ok"));
    SET_STRING_ELT(nms, 1, mkChar("LR"));
    SET_STRING_ELT(nms, 2, mkChar("W"));
    SET_STRING_ELT(nms, 3, mkChar("SR"));
    SET_STRING_ELT(nms, 4, mkChar("theta_hat"));
    SET_STRING_ELT(nms, 5, mkChar("theta_tilde"));
    setAttrib(out, R_NamesSymbol, nms);

    SET_VECTOR_ELT(out, 0, ScalarLogical(ok));
    SET_VECTOR_ELT(out, 1, ScalarReal(ok ? LR : NA_REAL));
    SET_VECTOR_ELT(out, 2, ScalarReal(ok ? W  : NA_REAL));
    SET_VECTOR_ELT(out, 3, ScalarReal(ok ? SR : NA_REAL));

    SEXP th = PROTECT(allocVector(REALSXP, k + q));
    SEXP tt = PROTECT(allocVector(REALSXP, k + q));
    for (int j = 0; j < k + q; j++) {
        REAL(th)[j] = theta_hat[j];
        REAL(tt)[j] = theta_tilde[j];
    }
    SET_VECTOR_ELT(out, 4, th);
    SET_VECTOR_ELT(out, 5, tt);

    R_Free(theta_hat); R_Free(theta_tilde);
    UNPROTECT(4);
    return out;
}

/* --------------------------------------------------------------------------
 * .Call: uma_replica_C(y, mX, mZ, col_restrita, B, alpha, crit_chisq)
 *   y ~ ja gerado no R (draw externo de Monte Carlo)
 *   faz fit_i + fit_r em y, depois o laco de bootstrap inteiro em C,
 *   devolve a matriz de rejeicao 6 x length(alpha).
 * -------------------------------------------------------------------------- */
SEXP uma_replica_C(SEXP y_, SEXP mX_, SEXP mZ_, SEXP col_restrita_,
                    SEXP B_, SEXP alpha_, SEXP crit_) {
    int n = LENGTH(y_);
    SEXP dimX = getAttrib(mX_, R_DimSymbol);
    SEXP dimZ = getAttrib(mZ_, R_DimSymbol);
    int k = INTEGER(dimX)[1];
    int q = INTEGER(dimZ)[1];
    int p = k + q;
    int col0 = INTEGER(col_restrita_)[0] - 1;
    int B = INTEGER(B_)[0];
    int nalpha = LENGTH(alpha_);
    double *alpha = REAL(alpha_);
    double *crit  = REAL(crit_);

    double *y  = REAL(y_);
    double *mX = REAL(mX_);
    double *mZ = REAL(mZ_);

    double LR_obs, W_obs, SR_obs;
    double *theta_hat   = (double *) R_Calloc((size_t)p, double);
    double *theta_tilde = (double *) R_Calloc((size_t)p, double);

    int ok = calcula_testes_core(y, mX, mZ, n, k, q, col0,
                                  &LR_obs, &W_obs, &SR_obs, theta_hat, theta_tilde);

    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP nms = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(nms, 0, mkChar("ok"));
    SET_STRING_ELT(nms, 1, mkChar("rej"));
    setAttrib(out, R_NamesSymbol, nms);

    if (!ok) {
        SET_VECTOR_ELT(out, 0, ScalarLogical(FALSE));
        SET_VECTOR_ELT(out, 1, R_NilValue);
        R_Free(theta_hat); R_Free(theta_tilde);
        UNPROTECT(2);
        return out;
    }

    /* parametros geradores do bootstrap: mu_b, phi_b a partir de theta_tilde */
    double *mu_b  = (double *) R_Calloc((size_t)n, double);
    double *phi_b = (double *) R_Calloc((size_t)n, double);
    compute_mu_phi(theta_tilde, k, q, mX, mZ, n, mu_b, phi_b);

    double *LRb = (double *) R_Calloc((size_t)B, double);
    double *Wb  = (double *) R_Calloc((size_t)B, double);
    double *SRb = (double *) R_Calloc((size_t)B, double);
    for (int b = 0; b < B; b++) { LRb[b] = NA_REAL; Wb[b] = NA_REAL; SRb[b] = NA_REAL; }

    double *yb = (double *) R_Calloc((size_t)n, double);
    double *th_hat_b   = (double *) R_Calloc((size_t)p, double);
    double *th_tilde_b = (double *) R_Calloc((size_t)p, double);

    GetRNGstate();
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < n; i++) {
            double a = mu_b[i] * phi_b[i];
            double bb2 = (1.0 - mu_b[i]) * phi_b[i];
            double yy = rbeta(a, bb2);
            if (yy < 1e-8) yy = 1e-8;
            if (yy > 1 - 1e-8) yy = 1 - 1e-8;
            yb[i] = yy;
        }
        double lr_b, w_b_, sr_b;
        int ok_b = calcula_testes_core(yb, mX, mZ, n, k, q, col0,
                                        &lr_b, &w_b_, &sr_b, th_hat_b, th_tilde_b);
        if (ok_b) { LRb[b] = lr_b; Wb[b] = w_b_; SRb[b] = sr_b; }
    }
    PutRNGstate();

    /* rejeicoes: 6 (LR,W,SR,LR*,W*,SR*) x nalpha */
    SEXP rej = PROTECT(allocMatrix(REALSXP, 6, nalpha));
    double *rejp = REAL(rej);
    memset(rejp, 0, sizeof(double) * (size_t)6 * nalpha);

    for (int j = 0; j < nalpha; j++) {
        rejp[0 + j * 6] = (LR_obs > crit[j]) ? 1.0 : 0.0; /* LR  */
        rejp[1 + j * 6] = (W_obs  > crit[j]) ? 1.0 : 0.0; /* W   */
        rejp[2 + j * 6] = (SR_obs > crit[j]) ? 1.0 : 0.0; /* SR  */

        /* bootstrap p-valores (Davison & Hinkley, ajuste +1/+1) */
        const double *stats[3] = {LRb, Wb, SRb};
        double obs_v[3] = {LR_obs, W_obs, SR_obs};
        for (int s = 0; s < 3; s++) {
            int cnt = 0, tot = 0;
            for (int b = 0; b < B; b++) {
                if (R_FINITE(stats[s][b])) {
                    tot++;
                    if (stats[s][b] >= obs_v[s]) cnt++;
                }
            }
            if (tot >= 5) {
                double pval = (1.0 + cnt) / ((double)tot + 1.0);
                rejp[(3 + s) + j * 6] = (pval < alpha[j]) ? 1.0 : 0.0;
            }
        }
    }

    SEXP dimnms = PROTECT(allocVector(VECSXP, 2));
    SEXP rownms = PROTECT(allocVector(STRSXP, 6));
    SET_STRING_ELT(rownms, 0, mkChar("LR"));
    SET_STRING_ELT(rownms, 1, mkChar("W"));
    SET_STRING_ELT(rownms, 2, mkChar("SR"));
    SET_STRING_ELT(rownms, 3, mkChar("LR*"));
    SET_STRING_ELT(rownms, 4, mkChar("W*"));
    SET_STRING_ELT(rownms, 5, mkChar("SR*"));
    SET_VECTOR_ELT(dimnms, 0, rownms);
    SET_VECTOR_ELT(dimnms, 1, R_NilValue); /* colnames (=alpha) atribuidos no lado R */
    setAttrib(rej, R_DimNamesSymbol, dimnms);

    SET_VECTOR_ELT(out, 0, ScalarLogical(TRUE));
    SET_VECTOR_ELT(out, 1, rej);

    R_Free(theta_hat); R_Free(theta_tilde);
    R_Free(mu_b); R_Free(phi_b);
    R_Free(LRb); R_Free(Wb); R_Free(SRb);
    R_Free(yb); R_Free(th_hat_b); R_Free(th_tilde_b);

    UNPROTECT(5);
    return out;
}

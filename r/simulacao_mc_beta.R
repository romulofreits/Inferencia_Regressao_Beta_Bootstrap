
## =============================================================================
##  beta_testes_mc.R
##
##  Estrutura:
##    1. Log-verossimilhança irrestrita e restrita (H0: beta2 = 0)
##    2. Escore analítico e matriz de Fisher numérica
##    3. Estatísticas LR, W, SR e suas versões bootstrap (LR*, W*, SR*)
##    4. Simulação de Monte Carlo paralela (future_lapply)
##    5. Tabela de tamanho no formato do artigo (Tabelas 1-3)
##
##  Dependências: future, future.apply
##  Instalar se necessário:
##    install.packages(c("future", "future.apply"))
## =============================================================================

suppressPackageStartupMessages({
  library(future)
  library(future.apply)
})

## ── Configuração do plano paralelo ──────────────────────────────────────────
plan(multisession, workers = max(1L, availableCores() - 1L))
cat("Executando com", nbrOfWorkers(), "workers.\n")

## =============================================================================
## BLOCO 1 — MODELO BETA (LIGAÇÃO LOGIT / LOG)
## =============================================================================

## 1a. Log-verossimilhança beta (vetorizada, usa dbeta internamente)
##     theta = c(beta0, beta1, gamma0, gamma1)
##     mu_t  = plogis(beta0 + beta1 * x_t)
##     phi_t = exp(gamma0 + gamma1 * z_t)
loglik_beta <- function(theta, y, mX, mZ) {
  mu  <- plogis(mX %*% theta[seq_len(ncol(mX))])
  phi <- exp(mZ %*% theta[ncol(mX) + seq_len(ncol(mZ))])
  a   <- as.vector(mu)  * as.vector(phi)
  b   <- (1 - as.vector(mu)) * as.vector(phi)
  if (any(a < 1e-6) || any(b < 1e-6)) return(-1e15)
  ll <- sum(dbeta(y, a, b, log = TRUE))
  if (!is.finite(ll)) -1e15 else ll
}

## 1b. Escore analítico (gradiente de loglik_beta w.r.t. theta)
##     Derivação via regra da cadeia:
##       dU/d(beta) = X' * Phi * T * (y* - mu*)
##       dU/d(gamma)= Z' * Phi * (M*(y* - mu*) + (ydag - mu_dag))
##     onde y* = log(y/(1-y)),  ydag = log(1-y)
escore_beta <- function(theta, y, mX, mZ) {
  k <- ncol(mX); q <- ncol(mZ)
  mu  <- as.vector(plogis(mX %*% theta[1:k]))
  phi <- as.vector(exp(mZ %*% theta[k + 1:q]))
  
  ystar <- log(y / (1 - y))
  ydag  <- log(1 - y)
  
  mustar  <- digamma(mu * phi) - digamma((1 - mu) * phi)
  mu_dag  <- digamma((1 - mu) * phi) - digamma(phi)
  
  dmu_deta <- mu * (1 - mu)   # derivada da ligação logit
  
  res_mu  <- ystar - mustar
  w_beta  <- phi * dmu_deta * res_mu   # peso para beta
  
  res_phi <- mu * res_mu + (ydag - mu_dag)
  w_gamma <- phi * res_phi              # peso para gamma (dphi/dvth = phi)
  
  Ubeta  <- as.vector(t(mX) %*% w_beta)
  Ugamma <- as.vector(t(mZ) %*% w_gamma)
  c(Ubeta, Ugamma)
}

## 1c. Matriz de informação de Fisher esperada K(theta)
##     Kbb  = X' diag(phi^2 * dmu^2 * V*) X
##     Kbg  = X' diag(phi * dmu * (mu*V* + C)) Z
##     Kgg  = Z' diag(phi^2 * (mu^2*V* + 2mu*C + Vdag)) Z
fisher_beta <- function(theta, mX, mZ) {
  k <- ncol(mX); q <- ncol(mZ)
  mu  <- as.vector(plogis(mX %*% theta[1:k]))
  phi <- as.vector(exp(mZ %*% theta[k + 1:q]))
  
  Vstar <- trigamma(mu * phi) + trigamma((1 - mu) * phi)
  Vdag  <- trigamma((1 - mu) * phi) - trigamma(phi)
  Cvec  <- -trigamma((1 - mu) * phi)
  
  dmu <- mu * (1 - mu)
  
  wbb <- phi^2 * dmu^2 * Vstar
  wbg <- phi   * dmu   * (mu * Vstar + Cvec) * phi  # dphi/dvth = phi
  wgg <- phi^2 * (mu^2 * Vstar + 2 * mu * Cvec + Vdag)
  
  Kbb <- t(mX * wbb) %*% mX
  Kbg <- t(mX * wbg) %*% mZ
  Kgg <- t(mZ * wgg) %*% mZ
  
  rbind(cbind(Kbb, Kbg),
        cbind(t(Kbg), Kgg))
}

## =============================================================================
## BLOCO 2 — ESTIMAÇÃO POR MÁXIMA VEROSSIMILHANÇA
## =============================================================================

## 2a. Estimação irrestrita: otimiza theta = (beta0, beta1, gamma0, gamma1)
emv_irrestrito <- function(y, mX, mZ, start = NULL) {
  k <- ncol(mX); q <- ncol(mZ)
  if (is.null(start)) {
    eta0   <- qlogis(pmin(pmax(y, 1e-4), 1 - 1e-4))
    b_init <- tryCatch(coef(lm.fit(mX, eta0)), error = function(e) rep(0, k))
    start  <- c(b_init, log(10), rep(0, q - 1))
  }
  neg_ll <- function(th) -loglik_beta(th, y, mX, mZ)
  neg_gr <- function(th) -escore_beta(th, y, mX, mZ)
  
  fit <- tryCatch(
    optim(start, neg_ll, gr = neg_gr, method = "BFGS",
          control = list(maxit = 500, reltol = 1e-10, fnscale = 1)),
    error = function(e) NULL)
  
  if (is.null(fit) || fit$convergence != 0)
    fit <- tryCatch(
      optim(start, neg_ll, method = "Nelder-Mead",
            control = list(maxit = 3000, reltol = 1e-10)),
      error = function(e) NULL)
  
  if (is.null(fit)) return(NULL)
  list(theta = fit$par, loglik = -fit$value, conv = fit$convergence)
}

## 2b. Estimação restrita: H0: beta_j = 0 (remove coluna j de mX)
##     col_restrita: índice (1-based) da coluna de mX a ser removida
emv_restrito <- function(y, mX, mZ, col_restrita = 2L, start = NULL) {
  mX_r <- mX[, -col_restrita, drop = FALSE]
  k_r  <- ncol(mX_r); q <- ncol(mZ)
  if (is.null(start)) {
    eta0   <- qlogis(pmin(pmax(y, 1e-4), 1 - 1e-4))
    b_init <- tryCatch(coef(lm.fit(mX_r, eta0)), error = function(e) rep(0, k_r))
    start  <- c(b_init, log(10), rep(0, q - 1))
  }
  neg_ll_r <- function(th_r) -loglik_beta(th_r, y, mX_r, mZ)
  neg_gr_r <- function(th_r) -escore_beta(th_r, y, mX_r, mZ)
  
  fit <- tryCatch(
    optim(start, neg_ll_r, gr = neg_gr_r, method = "BFGS",
          control = list(maxit = 500, reltol = 1e-10)),
    error = function(e) NULL)
  
  if (is.null(fit) || fit$convergence != 0)
    fit <- tryCatch(
      optim(start, neg_ll_r, method = "Nelder-Mead",
            control = list(maxit = 3000, reltol = 1e-10)),
      error = function(e) NULL)
  
  if (is.null(fit)) return(NULL)
  
  ## reconstrói theta completo inserindo 0 na posição col_restrita
  theta_r   <- fit$par
  theta_full <- numeric(ncol(mX) + q)
  idx_r      <- seq_len(ncol(mX) + q)[-( col_restrita )]
  theta_full[idx_r]        <- theta_r
  theta_full[col_restrita] <- 0.0
  
  list(theta      = theta_full,
       theta_rest = theta_r,
       loglik     = -fit$value,
       conv       = fit$convergence,
       mX_rest    = mX_r)
}

## =============================================================================
## BLOCO 3 — ESTATÍSTICAS DE TESTE (LR, W, SR)
## =============================================================================

##  Retorna vetor c(LR, W, SR) ou NA's se a estimação falhar.
##  col_restrita: coluna de mX correspondente ao parâmetro testado (beta2 → 2)
calcula_testes <- function(y, mX, mZ, col_restrita = 2L) {
  na_out <- c(LR = NA_real_, W = NA_real_, SR = NA_real_)
  
  fit_i <- emv_irrestrito(y, mX, mZ)
  fit_r <- emv_restrito(y, mX, mZ, col_restrita)
  if (is.null(fit_i) || is.null(fit_r) ||
      fit_i$conv != 0 || fit_r$conv != 0) return(na_out)
  
  th_hat   <- fit_i$theta
  th_tilde <- fit_r$theta   # theta completo com 0 na posição col_restrita
  
  ## -- LR --
  LR <- 2 * (fit_i$loglik - fit_r$loglik)
  LR <- max(LR, 0)
  
  ## -- Wald --
  K_hat     <- tryCatch(fisher_beta(th_hat, mX, mZ), error = function(e) NULL)
  K_hat_inv <- tryCatch(solve(K_hat), error = function(e) NULL)
  if (is.null(K_hat_inv)) return(na_out)
  Kww_inv <- K_hat_inv[col_restrita, col_restrita]
  W <- th_hat[col_restrita]^2 / Kww_inv
  
  ## -- Score --
  U_tilde   <- escore_beta(th_tilde, y, mX, mZ)
  K_tilde   <- tryCatch(fisher_beta(th_tilde, mX, mZ), error = function(e) NULL)
  K_tilde_inv <- tryCatch(solve(K_tilde), error = function(e) NULL)
  if (is.null(K_tilde_inv)) return(na_out)
  Komm <- K_tilde_inv[col_restrita, col_restrita]
  SR <- U_tilde[col_restrita]^2 * Komm
  
  c(LR = LR, W = W, SR = SR)
}

## =============================================================================
## BLOCO 4 — BOOTSTRAP PARAMÉTRICO SOB H0
## =============================================================================

##  Gera B réplicas bootstrap das 3 estatísticas, impondo H0.
##  Usa th_tilde (EMV restrito da amostra observada) como gerador.
bootstrap_h0 <- function(th_tilde, mX, mZ, B, col_restrita = 2L,
                         start_i = NULL, start_r = NULL) {
  n  <- nrow(mX)
  k  <- ncol(mX); q <- ncol(mZ)
  
  mu_b  <- as.vector(plogis(mX %*% th_tilde[1:k]))
  phi_b <- as.vector(exp(mZ %*% th_tilde[k + 1:q]))
  a_b   <- mu_b * phi_b
  b_b   <- (1 - mu_b) * phi_b
  
  mat <- matrix(NA_real_, nrow = B, ncol = 3,
                dimnames = list(NULL, c("LR", "W", "SR")))
  
  for (bb in seq_len(B)) {
    y_b <- rbeta(n, a_b, b_b)
    y_b <- pmin(pmax(y_b, 1e-8), 1 - 1e-8)
    mat[bb, ] <- calcula_testes(y_b, mX, mZ, col_restrita)
  }
  mat
}

## p-valor empírico (com ajuste +1/+1 de Davison & Hinkley, 1997 p.156)
pval_boot <- function(tau_obs, tau_boot) {
  tau_boot <- tau_boot[is.finite(tau_boot)]
  (1 + sum(tau_boot >= tau_obs)) / (length(tau_boot) + 1)
}

## =============================================================================
## BLOCO 5 — UMA RÉPLICA DE MONTE CARLO (usada no future_lapply)
## =============================================================================

##  Retorna vetor de 0/1 (rejeitou?) para os 6 testes, em cada nível alpha.
##  Retorna NULL se houver falha de convergência.
uma_replica <- function(dummy, vY_gen_params, mX, mZ, col_restrita,
                        alpha_vec, B, crit_chisq) {
  n   <- nrow(mX)
  a_v <- vY_gen_params$a
  b_v <- vY_gen_params$b
  
  y <- rbeta(n, a_v, b_v)
  y <- pmin(pmax(y, 1e-8), 1 - 1e-8)
  
  obs <- calcula_testes(y, mX, mZ, col_restrita)
  if (any(is.na(obs))) return(NULL)
  
  fit_r <- emv_restrito(y, mX, mZ, col_restrita)
  if (is.null(fit_r) || fit_r$conv != 0) return(NULL)
  
  bmat  <- bootstrap_h0(fit_r$theta, mX, mZ, B, col_restrita)
  
  n_alpha <- length(alpha_vec)
  ## matriz de rejeição: linhas = testes (LR,W,SR,LR*,W*,SR*), colunas = alphas
  rej <- matrix(0L, nrow = 6, ncol = n_alpha,
                dimnames = list(c("LR","W","SR","LR*","W*","SR*"), alpha_vec))
  
  for (j in seq_along(alpha_vec)) {
    alv <- alpha_vec[j]
    ## assintóticos
    rej["LR", j] <- as.integer(obs["LR"] > crit_chisq[j])
    rej["W",  j] <- as.integer(obs["W"]  > crit_chisq[j])
    rej["SR", j] <- as.integer(obs["SR"] > crit_chisq[j])
    ## bootstrap
    for (nm in c("LR","W","SR")) {
      col_b  <- bmat[, nm]
      col_b  <- col_b[is.finite(col_b)]
      if (length(col_b) < 5L) next
      rej[paste0(nm,"*"), j] <- as.integer(pval_boot(obs[nm], col_b) < alv)
    }
  }
  rej
}

## =============================================================================
## BLOCO 6 — SIMULAÇÃO DE MONTE CARLO PARALELA
## =============================================================================

simula_mc <- function(n,
                      beta0  = 1.5,
                      beta1  = 0.0,   # sob H0
                      gamma0 = 1.0,
                      gamma1 = 2.8,
                      alpha_vec = c(0.10, 0.05, 0.01),
                      R    = 1000L,
                      B    = 500L,
                      seed = 42L,
                      col_restrita = 2L) {
  
  set.seed(seed)
  
  ## -- design fixo (uniforme, replicado como no artigo) --
  x_base <- runif(10)
  reps   <- ceiling(n / 10)
  x_var  <- rep(x_base, reps)[1:n]
  
  mX <- cbind(1, x_var)
  mZ <- cbind(1, x_var)   # xti = ztj
  
  ## -- parâmetros verdadeiros sob H0 --
  mu_v  <- as.vector(plogis(beta0 + beta1 * x_var))   # beta1 = 0
  phi_v <- as.vector(exp(gamma0 + gamma1 * x_var))
  gen_params <- list(a = mu_v * phi_v, b = (1 - mu_v) * phi_v)
  
  ## -- valores críticos qui-quadrado(1) --
  crit_chisq <- qchisq(1 - alpha_vec, df = 1)
  
  ## -- réplicas em paralelo --
  cat(sprintf("  n = %d | R = %d | B = %d | workers = %d\n",
              n, R, B, nbrOfWorkers()))
  
  seeds_rep <- sample.int(.Machine$integer.max, R)
  
  resultados <- future_lapply(
    X              = seeds_rep,
    FUN            = function(s) {
      set.seed(s)
      uma_replica(
        dummy          = NULL,
        vY_gen_params  = gen_params,
        mX             = mX,
        mZ             = mZ,
        col_restrita   = col_restrita,
        alpha_vec      = alpha_vec,
        B              = B,
        crit_chisq     = crit_chisq
      )
    },
    future.seed    = TRUE,
    future.globals = list(
      gen_params    = gen_params,
      mX            = mX,
      mZ            = mZ,
      col_restrita  = col_restrita,
      alpha_vec     = alpha_vec,
      B             = B,
      crit_chisq    = crit_chisq,
      ## funções necessárias nos workers
      loglik_beta   = loglik_beta,
      escore_beta   = escore_beta,
      fisher_beta   = fisher_beta,
      emv_irrestrito= emv_irrestrito,
      emv_restrito  = emv_restrito,
      calcula_testes= calcula_testes,
      bootstrap_h0  = bootstrap_h0,
      pval_boot     = pval_boot,
      uma_replica   = uma_replica
    ),
    future.packages = character(0)
  )
  
  ## -- agrega resultados --
  validos  <- Filter(Negate(is.null), resultados)
  n_valido <- length(validos)
  
  acum <- Reduce(`+`, validos)
  taxa <- 100 * acum / n_valido   # em %
  
  list(n            = n,
       R_total      = R,
       R_validas    = n_valido,
       taxa_rejeicao = round(taxa, 1))
}

## =============================================================================
## BLOCO 7 — FORMATA E IMPRIME TABELA (estilo artigo)
## =============================================================================

##  Reproduz a estrutura de Tabelas 1-3 de Cribari-Neto & Queiroz (2014):
##    colunas agrupadas por nível alpha; dentro de cada grupo, colunas por n.
##    linhas = LR, SR, W, LR*, SR*, W*   (SR antes de W, como no artigo)
formata_tabela <- function(lista_res,
                           ns        = c(20, 30, 40),
                           alpha_vec = c(0.10, 0.05, 0.01),
                           titulo    = "Taxas de rejeição nula (%) — H0: beta2 = 0 (r=1)") {
  
  testes <- c("LR", "SR", "W", "LR*", "SR*", "W*")
  
  ## cabeçalho com separadores de grupo
  sep  <- strrep("-", 6 * length(ns) + 8)
  cat("\n", titulo, "\n", sep, "\n", sep = "")
  
  ## linha de grupos de alpha
  cat(sprintf("%-6s", ""))
  for (a in alpha_vec)
    cat(sprintf("  %s=%g%%%-*s", "alpha", a * 100,
                max(0, 6 * length(ns) - nchar(sprintf("alpha=%g%%", a * 100))), ""))
  cat("\n")
  
  ## linha de n dentro de cada grupo
  cat(sprintf("%-6s", "Teste"))
  for (a in alpha_vec)
    for (n in ns)
      cat(sprintf("%6d", n))
  cat("\n", sep, "\n", sep = "")
  
  ## linhas dos testes
  for (tst in testes) {
    cat(sprintf("%-6s", tst))
    for (a in alpha_vec) {
      a_chr <- as.character(a)
      for (n in ns) {
        res <- lista_res[[as.character(n)]]
        val <- res$taxa_rejeicao[tst, a_chr]
        cat(sprintf("%6.1f", val))
      }
    }
    cat("\n")
    if (tst == "W") cat(sprintf("%-6s\n", ""))   # linha em branco entre grupos
  }
  cat(sep, "\n")
  invisible(lista_res)
}

## =============================================================================
## BLOCO 8 — EXECUÇÃO PRINCIPAL
## =============================================================================

## ── Parâmetros da simulação ──────────────────────────────────────────────────
##  Artigo usa R=5000, B=1000. Para testes, use R_mc e B_boot menores.
##  Ajuste conforme o tempo disponível:
##    Rápido  (~5 min  com 4 cores): R_mc = 200,  B_boot = 100
##    Médio   (~30 min com 4 cores): R_mc = 1000, B_boot = 500
##    Completo(~3h    com 4 cores):  R_mc = 5000, B_boot = 1000

R_mc   <- 1000L   # réplicas Monte Carlo
B_boot <- 1000L    # réplicas bootstrap por réplica MC

## H0: beta2 = 0   (r = 1, k = q = 2)
## Parâmetros verdadeiros sob H0 (artigo, Tabela 1):
##   beta0=1.5, beta1=0, gamma0=1.0, gamma1=2.8
parametros <- list(
  beta0  = 1.5,
  beta1  = 0.0,   # H0 verdadeira
  gamma0 = 1.0,
  gamma1 = 2.8
)

ns        <- c(20L, 30L, 40L)
alpha_vec <- c(0.10, 0.05, 0.01)

## ── Loop sobre tamanhos amostrais ────────────────────────────────────────────
cat("====================================================\n")
cat("Bootstrap em Regressão Beta — Cribari-Neto & Queiroz\n")
cat("====================================================\n\n")
cat(sprintf("Configuração: R = %d  |  B = %d\n\n", R_mc, B_boot))

t0 <- proc.time()

lista_res <- setNames(
  lapply(ns, function(n) {
    cat(sprintf("Simulando n = %d ...\n", n))
    t1 <- proc.time()
    res <- simula_mc(
      n         = n,
      beta0     = parametros$beta0,
      beta1     = parametros$beta1,
      gamma0    = parametros$gamma0,
      gamma1    = parametros$gamma1,
      alpha_vec = alpha_vec,
      R         = R_mc,
      B         = B_boot,
      seed      = 100L + n,
      col_restrita = 2L
    )
    dt <- (proc.time() - t1)["elapsed"]
    cat(sprintf("  Concluído em %.1f s  |  %d réplicas válidas de %d\n\n",
                dt, res$R_validas, res$R_total))
    res
  }),
  as.character(ns)
)

elapsed <- (proc.time() - t0)["elapsed"]
cat(sprintf("\nTempo total: %.1f s (%.1f min)\n", elapsed, elapsed / 60))

## ── Tabela final ─────────────────────────────────────────────────────────────
formata_tabela(
  lista_res,
  ns        = ns,
  alpha_vec = alpha_vec,
  titulo    = "Tabela — Taxas de rejeição nula (%) | H0: beta2 = 0 (r = 1)"
)

## Nível nominal de referência (linha tracejada visual)
cat("\nNível nominal de referência: 10.0 / 5.0 / 1.0\n")
cat("Valores próximos ao nominal indicam bom controle do erro tipo I.\n\n")

## ── Encerra plano paralelo ───────────────────────────────────────────────────
plan(sequential)

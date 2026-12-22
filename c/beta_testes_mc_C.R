## =============================================================================
##  beta_testes_mc_C.R
##
##  Versao do beta_testes_mc.R com o backend de estimacao (Fisher scoring)
##  e o laco de bootstrap parametrico implementados em C (betareg_fisher.c),
##  chamados uma vez por replica de Monte Carlo. O paralelismo entre replicas
##  de Monte Carlo continua em R via future_lapply.
##
##  Fluxo por replica MC (dentro do future_lapply):
##    1. R gera y ~ Beta(a,b) sob H0 (parametros verdadeiros)         [R]
##    2. .Call("uma_replica_C", ...) faz:                              [C]
##         - fit irrestrito (Fisher scoring)
##         - fit restrito   (Fisher scoring)
##         - LR, W, SR observados
##         - B replicas bootstrap inteiras (gera y*, refit, LR*/W*/SR*)
##         - matriz de rejeicao 6 x n_alpha
##
##  Compilar a biblioteca antes de rodar:
##    R CMD SHLIB betareg_fisher.c
##
##  Dependencias: future, future.apply
## =============================================================================

suppressPackageStartupMessages({
  library(future)
  library(future.apply)
})

## ── Caminho da biblioteca compilada ─────────────────────────────────────────
lib_stem <- file.path(lib_dir, "betareg_fisher")
lib_path <- paste0(lib_stem, .Platform$dynlib.ext)

if (!file.exists(lib_path)) {
  cat("Compilando betareg_fisher.c ...\n")
  status <- system2("R", c("CMD", "SHLIB", shQuote(file.path(lib_dir, "betareg_fisher.c"))))
  if (status != 0 || !file.exists(lib_path)) {
    stop("Falha ao compilar betareg_fisher.c. Rode manualmente: R CMD SHLIB betareg_fisher.c")
  }
}

## Carrega no processo principal (util para testes/validação fora do future_lapply)
if (!is.loaded("uma_replica_C")) dyn.load(lib_path)

## Garante que a biblioteca esteja carregada no worker atual (cada worker do
ensure_lib_loaded <- function(path) {
  if (!is.loaded("uma_replica_C")) dyn.load(path)
  invisible(TRUE)
}

## ── Configuração do plano paralelo ──────────────────────────────────────────
plan(multisession, workers = max(1L, availableCores() - 1L))
cat("Executando com", nbrOfWorkers(), "núcleos.\n")

## =============================================================================
## 1 — WRAPPERS FINOS PARA AS FUNÇÕES EM C
## =============================================================================

## Espelha calcula_testes() do script original, mas roda o fit em C.
## Útil para validar a versão C contra a versão pura em R (ver bloco de teste
## no final do arquivo).
calcula_testes_C <- function(y, mX, mZ, col_restrita = 2L) {
  res <- .Call("calcula_testes_C", as.double(y),
               matrix(as.double(mX), nrow = nrow(mX)),
               matrix(as.double(mZ), nrow = nrow(mZ)),
               as.integer(col_restrita))
  if (!res$ok) return(c(LR = NA_real_, W = NA_real_, SR = NA_real_))
  c(LR = res$LR, W = res$W, SR = res$SR)
}

## Uma réplica de Monte Carlo inteira: y já é gerado no R (draw externo, sob
## os parâmetros verdadeiros), e todo o resto (fit_i, fit_r, laço bootstrap
## com B réplicas) roda dentro de uma única chamada .Call em C.
uma_replica_C <- function(y, mX, mZ, col_restrita, alpha_vec, B, crit_chisq) {
  res <- .Call("uma_replica_C", as.double(y),
               matrix(as.double(mX), nrow = nrow(mX)),
               matrix(as.double(mZ), nrow = nrow(mZ)),
               as.integer(col_restrita), as.integer(B),
               as.double(alpha_vec), as.double(crit_chisq))
  if (!res$ok) return(NULL)
  rej <- res$rej
  colnames(rej) <- as.character(alpha_vec)
  rownames(rej) <- c("LR", "W", "SR", "LR*", "W*", "SR*")
  rej
}

## =============================================================================
## 2 — SIMULAÇÃO DE MONTE CARLO PARALELA (usa o backend em C por réplica)
## =============================================================================

simula_mc_C <- function(n,
                        beta0  = 1.5,
                        beta1  = 0.0,   # sob H0
                        gamma0 = 1.0,
                        gamma1 = 2.8,
                        alpha_vec = c(0.10, 0.05, 0.01),
                        R    = 1000L,
                        B    = 500L,
                        seed = 42L,
                        col_restrita = 2L,
                        lib_path = lib_path) {

  set.seed(seed)

  x_base <- runif(10)
  reps   <- ceiling(n / 10)
  x_var  <- rep(x_base, reps)[1:n]

  mX <- cbind(1, x_var)
  mZ <- cbind(1, x_var)

  ## -- parâmetros verdadeiros sob H0 --
  mu_v  <- as.vector(plogis(beta0 + beta1 * x_var))   # beta1 = 0
  phi_v <- as.vector(exp(gamma0 + gamma1 * x_var))
  a_v   <- mu_v * phi_v
  b_v   <- (1 - mu_v) * phi_v

  ## -- valores críticos qui-quadrado(1) --
  crit_chisq <- qchisq(1 - alpha_vec, df = 1)

  cat(sprintf("  n = %d | R = %d | B = %d | workers = %d\n",
              n, R, B, nbrOfWorkers()))

  seeds_rep <- sample.int(.Machine$integer.max, R)

  resultados <- future_lapply(
    X   = seeds_rep,
    FUN = function(s) {
      ensure_lib_loaded(lib_path)
      set.seed(s)
      y <- rbeta(length(a_v), a_v, b_v)
      y <- pmin(pmax(y, 1e-8), 1 - 1e-8)
      uma_replica_C(y, mX, mZ, col_restrita, alpha_vec, B, crit_chisq)
    },
    future.seed    = TRUE,
    future.globals = list(
      a_v = a_v, b_v = b_v, mX = mX, mZ = mZ,
      col_restrita = col_restrita, alpha_vec = alpha_vec,
      B = B, crit_chisq = crit_chisq, lib_path = lib_path,
      ensure_lib_loaded = ensure_lib_loaded,
      uma_replica_C = uma_replica_C
    ),
    future.packages = character(0)
  )

  validos  <- Filter(Negate(is.null), resultados)
  n_valido <- length(validos)

  acum <- Reduce(`+`, validos)
  taxa <- 100 * acum / n_valido

  list(n            = n,
       R_total      = R,
       R_validas    = n_valido,
       taxa_rejeicao = round(taxa, 1))
}

## =============================================================================
## 3 — FORMATA E IMPRIME TABELA
## =============================================================================

formata_tabela <- function(lista_res,
                           ns        = c(20, 30, 40),
                           alpha_vec = c(0.10, 0.05, 0.01),
                           titulo    = "Taxas de rejeição nula (%) — H0: beta2 = 0 (r=1)") {

  testes <- c("LR", "SR", "W", "LR*", "SR*", "W*")

  sep  <- strrep("-", 6 * length(ns) + 8)
  cat("\n", titulo, "\n", sep, "\n", sep = "")

  cat(sprintf("%-6s", ""))
  for (a in alpha_vec)
    cat(sprintf("  %s=%g%%%-*s", "alpha", a * 100,
                max(0, 6 * length(ns) - nchar(sprintf("alpha=%g%%", a * 100))), ""))
  cat("\n")

  cat(sprintf("%-6s", "Teste"))
  for (a in alpha_vec)
    for (n in ns)
      cat(sprintf("%6d", n))
  cat("\n", sep, "\n", sep = "")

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
    if (tst == "W") cat(sprintf("%-6s\n", ""))
  }
  cat(sep, "\n")
  invisible(lista_res)
}

## =============================================================================
## 4 — (OPCIONAL) VALIDAÇÃO: C vs R puro, numa amostra pequena
## =============================================================================
## Descomente para comparar calcula_testes_C() com a implementação em R do
## script original (beta_testes_mc.R), garantindo que Fisher scoring em C
## chega nas mesmas estatísticas (a menos de tolerância numérica) que o
## optim()/BFGS em R.
##
## source("beta_testes_mc.R")  # carrega calcula_testes() em R puro
## set.seed(1)
## x_teste <- runif(20)
## mXt <- cbind(1, x_teste); mZt <- cbind(1, x_teste)
## mu_t  <- plogis(1.5 + 0 * x_teste)
## phi_t <- exp(1.0 + 2.8 * x_teste)
## yt <- rbeta(20, mu_t * phi_t, (1 - mu_t) * phi_t)
## print(calcula_testes(yt, mXt, mZt, 2L))     # versão R
## print(calcula_testes_C(yt, mXt, mZt, 2L))   # versão C

## =============================================================================
## 5 — EXECUÇÃO PRINCIPAL
## =============================================================================

R_mc   <- 1000L   # réplicas Monte Carlo
B_boot <- 1000L   # réplicas bootstrap por réplica MC

parametros <- list(
  beta0  = 1.5,
  beta1  = 0.0,   # H0 verdadeira
  gamma0 = 1.0,
  gamma1 = 2.8
)

ns        <- c(20L, 30L, 40L)
alpha_vec <- c(0.10, 0.05, 0.01)

cat("====================================================\n")
cat("Bootstrap em Regressão Beta (backend C: Fisher scoring)\n")
cat("====================================================\n\n")
cat(sprintf("Configuração: R = %d  |  B = %d\n\n", R_mc, B_boot))

t0 <- proc.time()

lista_res <- setNames(
  lapply(ns, function(n) {
    cat(sprintf("Simulando n = %d ...\n", n))
    t1 <- proc.time()
    res <- simula_mc_C(
      n         = n,
      beta0     = parametros$beta0,
      beta1     = parametros$beta1,
      gamma0    = parametros$gamma0,
      gamma1    = parametros$gamma1,
      alpha_vec = alpha_vec,
      R         = R_mc,
      B         = B_boot,
      seed      = 100L + n,
      col_restrita = 2L,
      lib_path  = lib_path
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

formata_tabela(
  lista_res,
  ns        = ns,
  alpha_vec = alpha_vec,
  titulo    = "Tabela — Taxas de rejeição nula (%) | H0: beta2 = 0 (r = 1) [backend C]"
)

cat("\nNível nominal de referência: 10.0 / 5.0 / 1.0\n")
cat("Valores próximos ao nominal indicam bom controle do erro tipo I.\n\n")

plan(sequential)

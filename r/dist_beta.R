# Função de densidade
d.beta = function(y, p, q) {
  if (p <= 0 || q <= 0)
    stop("Os parâmetros p e q devem ser positivos.")
  
  dens = ifelse(
    y > 0 & y < 1,
    gamma(p + q)/(gamma(p)*gamma(q)) * y^(p - 1) * (1 - y)^(q - 1), 0
  )
  return(dens)
}


d.beta(y = 0.5, p = 2, q = 3)

# Função de distrbuição
fda.beta = function(y, p, q) {
  if (p <= 0 || q <= 0)
    stop("Os parâmetros p e q devem ser positivos.")
  if (y <= 0) return(0)
  if (y >= 1) return(1)
  integrando = function(t) {
    gamma(p + q)/(gamma(p)*gamma(q)) *
      t^(p - 1) * (1 - t)^(q - 1)
  }
  integrate(integrando, lower = 0, upper = y)$value
}


fda.beta(0.5, 2, 3)
pbeta(0.5, 2, 3)


# graficos para a densidade variando os valores de p e q 

pdf("densidade_beta.pdf", width = 8, height = 6)
par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))
y = seq(0.001, 0.999, length.out = 1000)

parametros = list(
  c(0.5, 0.5),
  c(1, 1),
  c(2, 2),
  c(2, 5),
  c(5, 2),
  c(5, 5)
)

for(i in 1:length(parametros)){
  p = parametros[[i]][1]
  q = parametros[[i]][2]
  dens = d.beta(y, p, q)
  plot(y, dens,
       type = "l",
       lwd = 2,
       xlab = "y",
       ylab = "f(y)",
       main = paste("p =", p, ", q =", q))
}

dev.off()


# log-verossimilhança
loglik_beta = function(theta, y){
  p = theta[1]
  q = theta[2]
  t = length(y)
  t*(lgamma(p+q) - lgamma(p) - lgamma(q)) + (p-1)*sum(log(y)) + (q-1)*sum(log(1-y))
}

# vetor escore
score_beta = function(theta, y){
  p = theta[1]
  q = theta[2]
  n = length(y)
  
  c( n*(digamma(p+q)-digamma(p)) + sum(log(y)), 
     n*(digamma(p+q)-digamma(q)) + sum(log(1-y)) )
}




bfgs_beta = function(y, p0 = 1, q0 = 1, tol = 1e-8, maxit = 100){
  theta = c(p0,q0)
  p = length(theta)
  B = diag(p)
  
  for(iter in 1:maxit){
    g = score_beta(theta,y)
    if(max(abs(g)) < tol)
      break
    d = B %*% g
    
    alpha = 1
    theta_new = theta + alpha*d
  
    while(any(theta_new <= 0)){
      
      alpha = alpha/2
      
      theta_new <- theta + alpha*d
      
      if(alpha < 1e-8)
        stop("Step size muito pequeno.")
    }
    
    g_new <- score_beta(theta_new,y)
    
    s <- theta_new - theta
    
    z <- g_new - g
    
    rho <- 1/as.numeric(t(z)%*%s)
    
    I <- diag(p)
    
    B <- (I-rho*s%*%t(z)) %*%
      B %*%
      (I-rho*z%*%t(s)) +
      rho*s%*%t(s)
    
    theta <- theta_new
  }
  
  list(
    par = theta,
    gradient = score_beta(theta,y),
    iter = iter
  )
}





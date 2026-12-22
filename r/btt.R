# correção de viés via bootstrap

nobs = 20; nboot = 1000
set.seed(1987) # semente de geração y
y = rexp(nobs, rate = 1/2)
thetachapeu = sqrt(mean(y))*log(5+median(y))
thetachapeub = rep(NA, nboot)

set.seed(2008) # semente bootstrap
for(i in 1:nboot){
  yb = sample(y, replace = TRUE)
  thetachapeub[i] = sqrt(mean(yb))*log(5+median(yb))
}

# estimativa original
thetachapeu

# estimativa bootstrap corrigida por viés
thetachapeubc = 2*thetachapeu - mean(thetachapeub)
thetachapeubc

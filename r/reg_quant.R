# semente para geração dos dados
set.seed(1987)
# geração dos dados
d = data.frame(x=1:50, y=runif(50))
# estimativa da regressão quantílica para a mediana
rq1 = quantreg::rq(y~x, tau=0.50, data=d)
# função a ser usada no bootstrap
rq.coef = function(data, i){
  data.i = data[i, ]
  rq.reg = quantreg::rq(y~x, tau=0.50, data=data.i)
  c(coef(rq.reg))
}
# semente para o bootstrap
set.seed(2008)
# bootstrap
rq.boot = boot::boot(d, rq.coef, R=2000)

# regressão quantílica estimada
rq1

# intervalo de confiança BCa com 2000 réplicas
boot::boot.ci(rq.boot, index=2, conf=0.95, type="bca")



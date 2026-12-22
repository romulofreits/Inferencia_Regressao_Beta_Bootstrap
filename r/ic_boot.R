mc.ic.boot = function(nrep = 10000, nboot = 1000, nobs = 20, 
                      theta = 10, semente = 1987, alfa = 0.05){
  
  # nrep: número de réplicas de Monte carlo
  # nboot: número de réplicas de bootstrap
  # nobs: tamanho da amostra
  # semente: semente do gerador de números aleatórios
  # theta: valor veradadeiro da variância, N(0, theta)
  
  # início de cronometragem
  tempo.inicio = Sys.time()
  
  # desvio-padrão
  dp = sqrt(theta)
  
  # semente para geração de números aleatórios
  set.seed(semente)
  
  # arrays para armazenamento
  mMLE = matrix(NA, nrep)
  mMLEboot = matrix(NA, nboot)
  tauboot = rep(NA, nboot)
  
  # contadores de cobertura
  contadorIC = 0
  contadorICB = 0
  contadorICB2 = 0
  
  # alfa/2 e 1-alfa/2, quantil normal
  alfainf = alfa/2 
  alfasup = 1-(alfa/2)
  quantilnormal = qnorm(alfasup)
  
  # laço de monte Carlo
  for (i in 1:nrep) {
    # dados gerados
    y = rnorm(nobs, mean=0, sd=dp)
    # estimativa MV
    ybarra = mean(y)
    mMLE[i] = mean((y-ybarra)^2)
    sigmachapeu = sqrt(mMLE[i])
    # bootstrap paramétrico
    for (j in 1:nboot) {
      # dados bootstrap
      yb = rnorm(nobs, mean=ybarra, sd=sigmachapeu)
      # estimativa bootstrap
      ybarrab = mean(yb)
      mMLEboot[j] = mean((yb-ybarrab)^2)
      # tau
      tauboot[j] = ((mMLEboot[j] - mMLE[i]) /
                      sqrt(2*mMLEboot[j]^2/nobs)) # ep assintótico
    }
    
    # intervalo de confinaça asintótico
    aVar = 2*(mMLE[i])^2/nobs
    limiteICinf = mMLE[i] - sqrt(aVar)*quantilnormal
    limiteICsup = mMLE[i] + sqrt(aVar)*quantilnormal
    
    # limites do intervalo bootstrap percentil
    limiteICBinf = quantile(mMLEboot, alfainf)
    limiteICBsup = quantile(mMLEboot, alfasup)
    
    # limites do intervalo bootstrap t
    limiteICB2inf = mMLE[i] - sqrt(aVar)*quantile(tauboot, alfasup)
    limiteICB2sup = mMLE[i] - sqrt(aVar)*quantile(tauboot, alfainf)
    
    # atualização dos contadores de cobertura
    if(theta > limiteICinf && theta < limiteICsup)
      contadorIC = contadorIC + 1
    if(theta > limiteICBinf && theta < limiteICBsup)
      contadorICB = contadorICB + 1
    if(theta > limiteICB2inf && theta < limiteICB2sup)
      contadorICB2 = contadorICB2 + 1
  }
  
  # coberturas estimadas
  coberturaIC = 100*contadorIC/nrep
  coberturaICB = 100*contadorICB/nrep
  coberturaICB2 = 100*contadorICB2/nrep
  
  # cálculo do tempo de execução
  tempo.fim = Sys.time()
  tempo.exec = tempo.fim - tempo.inicio
  
  # resultados da simulação organizados em lista
  resultado = list(nrep = nrep, nobs = nobs, 
                   cobICassintotico = coberturaIC, 
                   cobICpercentil = coberturaICB,
                   cobICboott = coberturaICB2,
                   tempo = tempo.exec)
  return(resultado)
}

res = mc.ic.boot()
res


# Intervalo de confiança percentil

nobs = 20; nboot = 1000
set.seed(1987)
y = rexp(nobs, rate = 1/2)
thetachapeu = sqrt(mean(y))*log(5+median(y))
thetachapeub = rep(NA, nboot)
set.seed(2008)
for (i in 1:nboot) {
  yb = sample(y, replace = TRUE)
  thetachapeub[i] = sqrt(mean(yb))*log(5+median(yb))
}
thetachapeu
# IC percentil de 90%
quantile(thetachapeub, c(0.05, 0.95))





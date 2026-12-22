# Formataremos um código como uma função que recebe como argumentos: (i) o número de réplicas de Monte Carlo (valor default:10000), (ii) o número de réplicas de bootstrap (valor default: 1000), (iii) o número de observações (valor default: 20). (iv) a semente do gerador de números aleatórios (valor default: 1987) e (v) o valor verdadeiro de \theta (valor default: 10)

# Usaremos bootstrap paramétrico

uniforme.bootp = function(nrep = 10000, nboot = 1000, 
                          nobs = 20, semente = 1987, theta = 10){
  
  # nrep: número de réplicas de Monte carlo
  # nboot: número de réplicas de bootstrap
  # nobs: tamanho da amostra
  # semente: semente do gerador de números aleatórios
  # theta: valor veradadeiro do parâmetro, U(0, theta)
  
  # início de cronometragem
  tempo.inicio = Sys.time()
  
  # semente para geração de números aleatórios
  set.seed(semente)
  
  # arrays para armazenamento
  mMLE = matrix(NA, nrep, 2)
  mMLEboot = matrix(NA, nboot, 1)
  
  # laço de Monte Carlo
  for (i in 1:nrep) {
    # dados gerados
    nData = runif(nobs, min = 0, max = theta)
    # estimativa MV
    mle = max(nData)
    mMLE[i, 1] = mle
    # booststrap paramétrico
    for (j in 1:nboot) {
      # dados boostrap (sample para bootstrap np)
      mDataStar = runif(nobs, min = 0, max = mle)
      # estimativa bootstrap
      mMLEboot[j] = max(mDataStar)
    }
    # estimativa corrigida por viés
    mMLE[i, 2] = 2*mMLE[i, 1] - mean(mMLEboot)
  }
  
  # média, viés e viés relativo: EMV
  meanMLE = mean(mMLE[,1])
  biasMLE = mean(mMLE[,1]) - theta
  biasrelMLE = biasMLE / theta * 100
    
  # média, viés e viés relativo: estimador corrigido
  meanMLEbc = mean(mMLE[,2])
  biasMLEbc = mean(mMLE[,2]) - theta
  biasrelMLEbc = biasMLEbc / theta * 100
  
  # matriz de resultados
  mResultados = matrix(c(meanMLE, biasMLE, biasrelMLE,
                         meanMLEbc, biasMLEbc, biasrelMLEbc),
                       nrow = 3, ncol = 2, byrow = FALSE)
  colnames(mResultados) = c("EMV", "EMV-CV")
  rownames(mResultados) = c("média", "viés", "viés rel. (%)")
  
  # cálculo do tempo de execução
  tempo.fim = Sys.time()
  
  tempo.exec = tempo.fim - tempo.inicio
  
  # resultados da simulação organizados em lista
  resultado = list(nrep = nrep, nobs = nobs, semente = semente, 
                    resultados = round(mResultados, 4), 
                    tempo = tempo.exec)
  
  return(resultado)
}

res = uniforme.bootp()
res$tempo
res$resultados






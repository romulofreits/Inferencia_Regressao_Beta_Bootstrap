
setwd('/home/romulo/mestrado/s1/metodos-estatisticos-computacionais/projeto/')

install.packages("betareg")
library(betareg)
library(lmtest)

dados <- read.table("dados_aplicacao.txt", header = TRUE, sep = " ", dec = ".")
# Lê o arquivo separado por Tabulações (o padrão do read.delim)
dados <- read.delim("dados_aplicacao.txt", header = TRUE, sep = "\t", dec = ".")
# Uma janela vai abrir. Procure o arquivo dados_aplicacao.txt e clique em Abrir.
dados <- read.table(file.choose(), header = TRUE, sep = " ", dec = ".")

plot(dados$potencia_mw, dados$fs_observado, pch = 19)
grid()

# Ajusta o modelo com dispersão variável (var1 modelando mu e phi)
m1 <- betareg(fs_observado ~ potencia_mw | potencia_mw, data = dados)

# Exibe o resumo do modelo
summary(m1)

# Inferência em Modelos de Regressão Beta

### Uma avaliação comparativa dos testes assintóticos e bootstrap

![Linguagem R](https://img.shields.io/badge/R-276DC3?style=flat-square&logo=r&logoColor=white)
![Linguagem C](https://img.shields.io/badge/C-A8B9CC?style=flat-square&logo=c&logoColor=white)
![Linguagem Ox](https://img.shields.io/badge/Ox-34495E?style=flat-square)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white)

Projeto desenvolvido na disciplina de **Métodos Estatísticos Computacionais**, do Mestrado em Estatística da Universidade Federal de Pernambuco (UFPE).

## Relatório

A fundamentação teórica, as expressões das estatísticas de teste, a metodologia, os resultados numéricos e as rotinas computacionais estão disponíveis no [relatório completo (PDF)](Inferencia_Modelos_Regressao_Beta_Bootstrap.pdf).

## Sobre o projeto

O trabalho investiga o desempenho de testes de hipóteses em modelos de regressão beta com dispersão variável. A comparação é realizada entre os testes clássicos de razão de verossimilhanças, escore e Wald e suas respectivas versões calibradas por bootstrap paramétrico.

O objetivo principal é avaliar o controle do erro tipo I em amostras finitas, por meio de simulações de Monte Carlo, considerando diferentes tamanhos amostrais e níveis nominais de significância. Complementarmente, os procedimentos são aplicados a dados reais de consumo de gás em instalações prediais.

O estudo fundamenta-se em Cribari-Neto e Queiroz (2014).


## Metodologia

### Modelo de regressão beta

Consideram-se observações independentes com distribuição beta parametrizada em função da média e da precisão:

$$
Y_t \sim \operatorname{Beta}(\mu_t\phi_t,(1-\mu_t)\phi_t),
\qquad 0<\mu_t<1,\quad \phi_t>0.
$$

Nessa parametrização,

$$
\mathbb{E}(Y_t)=\mu_t,
\qquad
\operatorname{Var}(Y_t)=\frac{\mu_t(1-\mu_t)}{1+\phi_t}.
$$

A média e a precisão são modeladas por preditores de regressão distintos:

$$
\operatorname{logit}(\mu_t)=\mathbf{x}_t^\top\boldsymbol{\beta},
\qquad
\log(\phi_t)=\mathbf{z}_t^\top\boldsymbol{\gamma}.
$$

A estimação dos parâmetros é realizada por máxima verossimilhança, utilizando métodos de otimização numérica.

### Testes de hipóteses

| Teste | Versão assintótica | Versão bootstrap |
|---|:---:|:---:|
| Razão de verossimilhanças | RV | RV* |
| Escore | S | S* |
| Wald | W | W* |

Sob condições regulares, as estatísticas clássicas possuem distribuição assintótica qui-quadrado, com graus de liberdade iguais ao número de restrições impostas pela hipótese nula. Em amostras pequenas, essa aproximação pode produzir distorções de tamanho.

O bootstrap paramétrico permite aproximar a distribuição nula de cada estatística:

1. Ajustam-se os modelos restrito e irrestrito aos dados observados.
2. Geram-se amostras bootstrap a partir do modelo estimado sob a hipótese nula.
3. Recalculam-se as estatísticas de teste em cada amostra simulada.
4. A distribuição empírica das estatísticas é utilizada para calibrar a inferência.

### Simulações de Monte Carlo

| Configuração | Valores |
|---|---|
| Tamanhos amostrais principais | 20, 30 e 40 |
| Níveis nominais de significância | 1%, 5% e 10% |
| Réplicas de Monte Carlo | 1.000 |
| Réplicas bootstrap por réplica de Monte Carlo | 1.000 |
| Hipóteses nulas | $H_0:\beta_2=0$ e $H_0:\gamma_2=0$ |

O tamanho empírico é estimado pela proporção de rejeições da hipótese nula quando ela é verdadeira. Quanto mais próxima essa proporção estiver do nível nominal, melhor a calibração do teste naquele cenário.

## Aplicação a dados reais

O conjunto de dados, originalmente analisado por Zerbinatti (2008), contém 42 observações provenientes de medições realizadas pelo Instituto de Pesquisas Tecnológicas (IPT) e pela Companhia de Gás de São Paulo (COMGÁS).

O interesse consiste em modelar o **fator de simultaneidade**, uma proporção que relaciona a vazão adotada em um trecho da tubulação à vazão máxima possível. O modelo relaciona a média e a precisão desse fator à potência computada, transformada em escala logarítmica.

$$
\operatorname{logit}(\mu_t)=\beta_1+\beta_2\log(x_t),
\qquad
\log(\phi_t)=\gamma_1+\gamma_2\log(x_t).
$$

### Resultados da aplicação

| Hipótese nula | Teste | Valor-p assintótico | Valor-p bootstrap |
|---|---|---:|---:|
| $\beta_2=0$ | RV | < 0,0001 | 0,0010 |
| $\beta_2=0$ | Escore | < 0,0001 | 0,0010 |
| $\beta_2=0$ | Wald | < 0,0001 | 0,0010 |
| $\gamma_2=0$ | RV | 0,0713 | 0,1069 |
| $\gamma_2=0$ | Escore | 0,0709 | 0,0480 |
| $\gamma_2=0$ | Wald | 0,0669 | 0,1678 |

Os seis procedimentos indicaram uma associação significativa entre a potência computada e a média do fator de simultaneidade. Para o submodelo da precisão, os resultados foram sensíveis ao método escolhido: ao nível de 5%, apenas o teste escore bootstrap rejeitou a hipótese nula.

## Principais resultados

As simulações evidenciaram que a calibração bootstrap pode melhorar o controle do erro tipo I, sobretudo em amostras pequenas. O teste de Wald apresentou tendência à super-rejeição, enquanto o comportamento do teste escore variou conforme o parâmetro testado.

No cenário simulado com as covariáveis da aplicação real (n = 42), com 1.000 réplicas de Monte Carlo e 1.000 réplicas bootstrap, foram obtidas as seguintes taxas de rejeição sob a hipótese nula, para o nível nominal de 5%:

| Teste | $H_0:\beta_2=0$ | $H_0:\gamma_2=0$ |
|---|---:|---:|
| RV | 7,8% | 6,5% |
| Escore | 4,9% | 2,1% |
| Wald | 10,8% | 13,3% |
| RV bootstrap | 5,2% | 3,4% |
| Escore bootstrap | 5,5% | 3,6% |
| Wald bootstrap | 5,6% | 3,6% |

![Comparação do tamanho empírico dos testes assintóticos e bootstrap](imagens/tamanho_testes.png)

*Figura — Tamanho empírico em função do nível nominal para os parâmetros dos submodelos da média e da precisão, com n = 42. A linha ideal representa a igualdade entre tamanho empírico e nível nominal.*

### Resultados complementares

- **Poder empírico:** simulação adicional com n = 42 e diferentes valores de $\beta_2$ (0, −0,20, −0,50 e −0,79), utilizando 1.000 réplicas de Monte Carlo e 1.000 réplicas bootstrap.
- **Variação do tamanho amostral:** simulação exploratória com n = 42, 84, 126 e 210, replicando o desenho de covariáveis observado na aplicação. Essa execução utilizou 100 réplicas de Monte Carlo e 300 réplicas bootstrap; seus resultados possuem maior incerteza de Monte Carlo.

A comparação do poder deve considerar diferenças de tamanho entre os testes, uma vez que procedimentos liberais podem apresentar maiores taxas de rejeição tanto sob a hipótese nula quanto sob alternativas.

## Tecnologias e implementação computacional

- **R:** simulações, processamento dos resultados, visualização e computação paralela com o pacote `future`.
- **C:** implementação das rotinas computacionalmente intensivas e integração ao R pela interface nativa `.Call`.
- **Ox:** implementação das rotinas de estimação por máxima verossimilhança, dos testes e dos procedimentos de Monte Carlo e bootstrap.
- **LaTeX:** elaboração do relatório científico.

O relatório registra uma redução aproximada de 30 para 15 minutos no tempo de execução com a integração R/C, nas condições computacionais do estudo. Esse tempo depende do ambiente e da configuração utilizados.

## Estrutura do repositório

```text
Inferencia_Regressao_Beta_Bootstrap/
├── c/                 # Rotinas em C
├── imagens/           # Gráficos dos resultados
├── latex/             # Arquivos-fonte do relatório
├── ox/                # Rotinas em Ox
├── r/                 # Scripts em R
├── tabelas/           # Tabelas e resultados
├── Inferencia_Modelos_Regressao_Beta_Bootstrap.pdf
└── README.md
```

## Referências principais

- Cribari-Neto, F.; Queiroz, M. P. F. (2014). On testing inference in beta regressions. *Journal of Statistical Computation and Simulation*, 84(1), 186–203.
- Ferrari, S. L. P.; Cribari-Neto, F. (2004). Beta regression for modelling rates and proportions. *Journal of Applied Statistics*, 31(7), 799–815.
- Simas, A. B.; Barreto-Souza, W.; Rocha, A. V. (2010). Improved estimators for a general class of beta regression models. *Computational Statistics & Data Analysis*, 54, 348–366.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26.
- Zerbinatti, L. F. M. (2008). *Predição de fator de simultaneidade através de modelos de regressão para proporções contínuas*. Dissertação de mestrado, Universidade de São Paulo.

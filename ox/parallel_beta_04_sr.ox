/********************************************************************
FILE: parallel_beta_04_sr.ox
AUTHOR: Francisco Cribari-Neto
VERSION: 1.6.0 (does NOT redo replications with convergence
failures)
DATE: 2 November 2022
LAST REVISION: 27 May 2026
PURPOSE: Monte Carlo simulation on the maximum likelihood
estimators of the beta distribution parameters.
COMMENT: Parallel computing is used, Ox version >= 9.06 required.
To certify that the execution is indeed parallel, use the
-v flag when executing the code, that is run the program
as oxl -v filename. You should see in the output
a message that says "Remark: canonical loop is parallel".
**********************************************************************/

#include <oxstd.oxh>
#include <oxprob.oxh>
#import <maximize>

// função de log-verossimilhança e função escore (gradiente)
fLogLikBeta(const vP, const adFunc, const avScore, const amHessian, const vy, const nobs)

{
	decl p = max(0.001, vP[0]);	// evita que p seja zero
	decl q = max(0.001, vP[1]);	// evita que q seja zero
	decl pplusq = p + q;
	decl sumlogy = sumc(log(vy));
	decl sumlogoneminusy = sumc(log(1 - vy));
	adFunc[0] = nobs * (loggamma(pplusq) - loggamma(p) - loggamma(q))
	+ (p - 1) * sumlogy + (q - 1) * sumlogoneminusy;

	if(avScore)
	{
		decl digammapplusq = polygamma(pplusq, 0);
		(avScore[0])[0] = nobs * (digammapplusq - polygamma(p, 0)) + sumlogy;
		(avScore[0])[1] = nobs * (digammapplusq - polygamma(q, 0)) + sumlogoneminusy;
	}

	return 1; // 1 indicador de sucesso
 }

 // função que seleciona valores iniciais para otimização (método dos momentos)
startingValuesMethodMoments(const vP, const vy)
{
	decl meanY = meanc(vy);
	decl varY = varc(vy);

	if (varY < 1e-10) {
		varY = 1e-10;
	}

	decl oneMinusY = 1.0 - meanY;
	decl mmTerm2 = (meanY * oneMinusY) / varY - 1;

	decl pinit = meanY .* mmTerm2;
	decl qinit = oneMinusY .* mmTerm2;

	(vP[0])[0] = pinit > 0.0 ? pinit : 0.5;
}

// função que executa a simulação de Monte Carlo
runSimulation(cRep, nobs, parp, parq)
{
	// vetor de parametros (2 x 1)
	decl vTheta = parp | parq;
	// defina como TRUE para salvar as estimativas dos parâmetros em um arquivo
	// o nome do arquivo conterá os valores p e q e
	// o tamanho da amostra usado na simulação
	decl saveestimates = TRUE;
	// defina como TRUE se o hardware for UNIX ou baseado em UNIX (Linux, etc.)
	// e FALSE caso contrário
	decl unix = TRUE;
	// matrizes usadas para armazenar as estimativas dos parâmetros e o
	// status de convergência
	decl mle = zeros(2, cRep);
	decl convvec = ones(1, cRep);
	// contador de falhas de otimização
	serial decl cFailure = 0;
	// início da cronometragem do tempo de execução.
	decl exectime = timer();
	// gerador de números aleatórios e semente
	ranseed("MWC_52");
	ranseed(1914);
	// PRÓXIMA ETAPA: continua até a convergência (fraca ou forte) da otimização;
	// algoritmo: gera uma amostra aleatória, especificando o valor inicial;
	// valores para a otimização e realização da otimização;
	// escolha dos valores inciais: estimativa do método dos momentos e;
	// O último argumento de MaxBFGS determina se é analítico (FALSE)
	// ou gradiente numérico (TRUE)
	
	parallel for(decl i = 0; i < cRep; i++)
	{
		decl ir, vy, dfunc;
		decl vp = ones(2, 1);
		decl fn_loglik = [=](const vP, const adFunc, const avScore, const amHessian)
		{
			return fLogLikBeta(vP, adFunc, avScore, amHessian, vy, nobs);
		};

		vy = ranbeta(nobs, 1, parp, parq);
		startingValuesMethodMoments(&vp, vy);

		ir = MaxBFGS(fn_loglik, &vp, &dfunc, 0, FALSE);

		if(ir != MAX_WEAK_CONV && ir != MAX_CONV)
		{
			cFailure++;
			convvec[0][i] = 0;
		}
		// armazena as estimativas (mesmo em caso de falha de convergência)
		mle[][i] = vp;
	}
	decl nSucess = cRep - cFailure;

	if (nSucess == 0) {
		println("\nERRO CRÍTICO: Nenhuma replicação com convergência.");
		exit(1);
	}
	// filtrar sucessos de convergência usando convvec
		if (cFailure > 0) {
			mle = mle[][vecindex(convvec)];
		}

	decl momentsestimates = moments(mle');

	// resultados: estimação de p
	decl meanphat = momentsestimates[1][0];
	decl medianphat = quantiler(mle[0][], 0.5);
	decl biasphat = meanphat - parp;
	decl relbiasphat = biasphat / parp * 100;
	decl stddevphat = momentsestimates[2][0];
	decl rmsephat = meanr((mle[0][] - parp) .^ 2)^0.5;
	decl skewnessphat = momentsestimates[3][0];
	decl kurtosisphat = momentsestimates[4][0];
	decl mResultsp = meanphat | medianphat | biasphat | relbiasphat |
		stddevphat | rmsephat | skewnessphat | kurtosisphat;
	// resultados: estimação de q
	decl meanqhat = momentsestimates[1][1];
	decl medianqhat = quantiler(mle[1][], 0.5);
	decl biasqhat = meanqhat - parq;
	decl relbiasqhat = biasqhat / parq * 100;
	decl stddevqhat = momentsestimates[2][1];
	decl rmseqhat = meanr((mle[1][] - parq) .^ 2)^0.5;
	decl skewnessqhat = momentsestimates[3][1];
	decl kurtosisqhat = momentsestimates[4][1];
	decl mResultsq = meanqhat | medianqhat | biasqhat | relbiasqhat |
		stddevqhat | rmseqhat | skewnessqhat | kurtosisqhat;

	// resultados consolidados
	decl mResults = mResultsp ~ mResultsq;

	// imprimir informações sobre o programa e sua execução.
	print("\n");
	println("\t OX PROGRAM: ", oxfilename(0));
	println("\t OX VERSION: ", oxversion());
	println("\t DISTRIBUTION: BETA(p,q)");
	println("\t NUM. REPLICATIONS: ", cRep);
	println("\t NUM. OBSERVATIONS: ", nobs);
	println("\t DATE: ", date());
	println("\t TIME: ", time());
	print("\n");
	println("Recommended execution: oxl -rp3 ", oxfilename(0));

	// if UNIX-based system, get hardware and operating
	// system information
	if(unix)
	{
		println("\nSistema operacional: ");
		systemcall("uname -o");
		println("\Distribuição: ");
		systemcall("cat /etc/*-release | grep DISTRIB_DESCRIPTION");
		systemcall("cat /etc/*-release | grep PRETTY_NAME");
		println("\nKernel: ");
		systemcall("uname -r");
		println("\nProcessor (CPU): ");
		systemcall("cat /proc/cpuinfo | grep model | grep name");
		println("\nTotal memory: ");
		systemcall("cat /proc/meminfo | grep MemTotal");
	}
	// imprima os resultados
	println("\nValores dos parâmetros (p e q): ", vTheta);
	println("\nFalhas de convergência: ", cFailure, "; Taxa de falhas (%): ",
		"%.2f", cFailure/cRep * 100);
	println("\nRESULTADOS DA SIMULAÇÃO:");
	println("%r", {"média", "mediana", "viés", "viés relativo (%)", "desvio padrão",
		"erro quadrático médio", "assimetria", "curtose"},
		"%c", {"MLE p", "MLE q"}, "%12.4f", mResults);

	// imprimindo o tempo de execução
	println("Tempo de execução: ", timespan(exectime));

	// set the variable saveestimates to TRUE to save the parameter
	// estimates to a file; the filename will be like (e.g.)
	// mc-beta-mle-n20-p4-q8.mat (for sample size 20, p=4 and q=8);
	// it is a text file; the last argument (i.e., 1) in savemat
	// tells Ox not to include the matrix dimension in the first line
	// of the output file

	if(saveestimates)
	{
		decl outfilename = sprint("mc-beta-mle-n", nobs, "-p", parp, "-q", parq, ".mat");
		savemat(outfilename, mle', 1);
	}
}


main()
{
	/* arguments of function runSimulation:
	argumento 1: número de réplicas de Monte Carlo
	argumento 2: tamanho da amostra
	argumento 3: valor verdadeiro de p
	argumento 4: valor verdadeiro de q */
	runSimulation(100000, 50, 7.0, 14.0);
}

	






